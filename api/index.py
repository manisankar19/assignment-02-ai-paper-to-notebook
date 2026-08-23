import os
import re
import json
import asyncio
import tempfile
import traceback
import nbformat as nbf
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from openai import AsyncOpenAI
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from httpx import AsyncClient, ASGITransport
from datetime import timedelta
import base64
import httpx
import ast

from fastmcp import FastMCP
from mcp.client.streamable_http import streamable_http_client
from mcp.client.session import ClientSession
from mcp.shared.exceptions import McpError

# ---------------------------------------------------------
# MCP Server Setup (Stateless HTTP)
# ---------------------------------------------------------
mcp = FastMCP("arxiv-mcp-server")

@mcp.tool()
async def resolve_arxiv_paper(arxiv_id: str) -> dict:
    """
    Validates an ArXiv ID and returns metadata with the canonical PDF URL.
    """
    if not re.match(r'^\d{4}\.\d{4,5}(v\d+)?$', arxiv_id):
        raise ValueError(f"Invalid arXiv ID format: {arxiv_id}")
    
    return {
        "arxiv_id": arxiv_id,
        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    }

mcp_app = mcp.http_app(path="/", transport="streamable-http", stateless_http=True)

# ---------------------------------------------------------
# FastAPI App Setup
# ---------------------------------------------------------
app = FastAPI(title="AI Paper to Notebook", lifespan=mcp_app.lifespan)
app.mount("/api/mcp", mcp_app)

def clean_and_validate_cell(cell: dict) -> dict:
    source = cell.get("source", "")
    cell_type = cell.get("cell_type")
    
    if cell_type == "code":
        # 1. Strip Markdown Fences
        source = re.sub(r'^\s*```[a-zA-Z]*\n?', '', source)
        source = re.sub(r'\n?```\s*$', '', source)
        source = source.strip()
        
        if not source:
            raise ValueError("Empty code cell after stripping markdown fences.")
            
        # 2. Reject placeholders
        lower_src = source.lower()
        placeholders = ['...', 'todo', 'rest of code', 'implementation omitted', 'pass']
        for p in placeholders:
            if p in lower_src:
                raise ValueError(f"Unacceptable placeholder '{p}' found in code cell.")
                
        # 3. Simple float-valued slice repair (regex)
        def slice_replacer(match):
            inner = match.group(1)
            return f"[{re.sub(r'(?<!/)/(?!/)', '//', inner)}]"
        source = re.sub(r'\[(.*?)\]', slice_replacer, source)
        
        # 4. AST Validation
        try:
            ast.parse(source)
        except SyntaxError as e:
            raise ValueError(f"Invalid Python syntax in generated code: {e}")
            
        cell["source"] = source
        
    return cell

def cleanup_files(*filepaths):
    for filepath in filepaths:
        if filepath and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass

# ---------------------------------------------------------
# Frontend (mani-website-style)
# ---------------------------------------------------------
INDEX_HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Paper to Notebook</title>
    <style>
        /* mani-website-style: Apple-inspired */
        :root {
            --bg-color: #f5f5f7;
            --card-bg: #ffffff;
            --text-primary: #1d1d1f;
            --text-secondary: #86868b;
            --accent-blue: #0066cc;
            --accent-blue-hover: #005bb5;
            --border-radius-lg: 18px;
            --border-radius-md: 12px;
            --font-stack: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", sans-serif;
            --shadow-sm: 0 4px 14px rgba(0, 0, 0, 0.05);
            --transition-speed: 0.3s;
        }

        body {
            font-family: var(--font-stack);
            background-color: var(--bg-color);
            color: var(--text-primary);
            margin: 0;
            padding: 40px 20px;
            display: flex;
            justify-content: center;
        }

        .layout-grid {
            display: grid;
            grid-template-columns: minmax(auto, 600px) 0px;
            gap: 24px;
            max-width: 980px;
            width: 100%;
            transition: grid-template-columns var(--transition-speed) ease;
        }

        .layout-grid.show-log {
            grid-template-columns: minmax(auto, 500px) minmax(auto, 400px);
        }

        @media (max-width: 800px) {
            .layout-grid, .layout-grid.show-log {
                grid-template-columns: 1fr;
            }
        }

        .main-col {
            display: flex;
            flex-direction: column;
            gap: 24px;
        }

        .log-col {
            opacity: 0;
            overflow: hidden;
            transition: opacity var(--transition-speed) ease;
            display: flex;
            flex-direction: column;
        }

        .layout-grid.show-log .log-col {
            opacity: 1;
            overflow: visible;
        }

        h1 {
            font-size: 32px;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
            text-align: center;
            color: var(--text-primary);
        }

        .subtitle {
            text-align: center;
            color: var(--text-secondary);
            margin-top: 8px;
            margin-bottom: 24px;
            font-size: 17px;
        }

        .card {
            background: var(--card-bg);
            border-radius: var(--border-radius-lg);
            padding: 32px;
            box-shadow: var(--shadow-sm);
        }

        .toggle-group {
            display: flex;
            background: #e5e5ea;
            border-radius: 20px;
            padding: 4px;
            margin-bottom: 32px;
        }

        .toggle-btn {
            flex: 1;
            background: transparent;
            border: none;
            padding: 10px 0;
            border-radius: 16px;
            font-size: 15px;
            font-weight: 600;
            color: var(--text-secondary);
            cursor: pointer;
            transition: all var(--transition-speed) ease;
        }

        .toggle-btn.active {
            background: var(--card-bg);
            color: var(--text-primary);
            box-shadow: 0 2px 4px rgba(0,0,0,0.04);
        }

        label {
            display: block;
            font-size: 14px;
            font-weight: 600;
            margin-bottom: 8px;
            color: var(--text-primary);
        }

        input[type="text"], input[type="password"] {
            width: 100%;
            padding: 14px 16px;
            font-size: 15px;
            border: 1px solid #d2d2d7;
            border-radius: var(--border-radius-md);
            background-color: #f5f5f7;
            box-sizing: border-box;
            margin-bottom: 24px;
            transition: border-color var(--transition-speed) ease;
        }

        input[type="text"]:focus, input[type="password"]:focus {
            outline: none;
            border-color: var(--accent-blue);
            background-color: #ffffff;
        }

        /* Custom File Input */
        .file-upload-wrapper {
            position: relative;
            margin-bottom: 24px;
        }
        .file-upload-btn {
            display: block;
            width: 100%;
            padding: 24px;
            text-align: center;
            border: 2px dashed #d2d2d7;
            border-radius: var(--border-radius-md);
            color: var(--text-secondary);
            font-weight: 500;
            cursor: pointer;
            transition: all var(--transition-speed) ease;
            box-sizing: border-box;
        }
        .file-upload-btn:hover {
            border-color: var(--accent-blue);
            color: var(--accent-blue);
        }
        input[type="file"] {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            opacity: 0;
            cursor: pointer;
        }

        button.primary {
            width: 100%;
            padding: 14px;
            background-color: var(--accent-blue);
            color: #ffffff;
            border: none;
            border-radius: 24px; /* pill shape */
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: background-color var(--transition-speed) ease;
        }

        button.primary:hover:not(:disabled) {
            background-color: var(--accent-blue-hover);
        }

        button.primary:disabled {
            background-color: #a1c6ea;
            cursor: not-allowed;
        }

        /* Activity Log */
        .log-card {
            background: #1d1d1f;
            color: #f5f5f7;
            border-radius: var(--border-radius-lg);
            padding: 24px;
            flex: 1;
            display: flex;
            flex-direction: column;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 13px;
        }

        .log-header {
            display: flex;
            align-items: center;
            margin-bottom: 16px;
            font-weight: 600;
            font-family: var(--font-stack);
            font-size: 15px;
        }

        .status-dot {
            width: 10px;
            height: 10px;
            background-color: #34c759;
            border-radius: 50%;
            margin-right: 12px;
            box-shadow: 0 0 8px #34c759;
        }
        .status-dot.idle {
            background-color: #86868b;
            box-shadow: none;
        }
        .status-dot.error {
            background-color: #ff3b30;
            box-shadow: 0 0 8px #ff3b30;
        }

        .log-content {
            overflow-y: auto;
            flex: 1;
            line-height: 1.6;
        }

        .log-entry {
            margin-bottom: 8px;
            animation: fadeIn 0.3s ease;
        }
        .log-entry.error { color: #ff453a; }
        .log-entry.success { color: #32d74b; }
        .log-entry.system { color: #86868b; }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(4px); }
            to { opacity: 1; transform: translateY(0); }
        }

        /* Status messages under the form */
        #status {
            margin-top: 16px;
            padding: 12px 16px;
            border-radius: var(--border-radius-md);
            font-size: 14px;
            font-weight: 500;
            display: none;
            text-align: center;
        }
        .status-error { background: #fff0f0; color: #ff3b30; }
        .status-success { background: #f2fbf4; color: #34c759; }
        .status-info { background: #f0f7ff; color: var(--accent-blue); }

        .hidden { display: none !important; }
    </style>
</head>
<body>

<div class="layout-grid" id="layoutGrid">
    <div class="main-col">
        <div>
            <h1>Paper to Notebook</h1>
            <div class="subtitle">Convert research papers into interactive tutorials.</div>
        </div>

        <div class="card">
            <div class="toggle-group">
                <button type="button" class="toggle-btn active" id="tabUpload">Upload PDF</button>
                <button type="button" class="toggle-btn" id="tabArxiv">arXiv URL/ID</button>
            </div>

            <form id="convertForm">
                <div id="uploadSection">
                    <label>Research Paper (PDF)</label>
                    <div class="file-upload-wrapper">
                        <div class="file-upload-btn" id="fileLabel">Choose a PDF file...</div>
                        <input type="file" id="pdfFile" name="file" accept="application/pdf">
                    </div>
                </div>

                <div id="arxivSection" class="hidden">
                    <label for="arxivInput">arXiv Identifier or URL</label>
                    <input type="text" id="arxivInput" placeholder="e.g. 2403.03507 or https://arxiv.org/abs/2403.03507">
                </div>

                <label for="apiKey">OpenAI API Key</label>
                <input type="password" id="apiKey" name="api_key" placeholder="sk-..." required>

                <button type="submit" id="submitBtn" class="primary">Generate Notebook</button>
            </form>
            <div id="status"></div>
        </div>
    </div>

    <!-- MCP Activity Log -->
    <div class="log-col">
        <div class="log-card">
            <div class="log-header">
                <div class="status-dot idle" id="logDot"></div>
                MCP Activity Log
            </div>
            <div class="log-content" id="logContent">
                <div class="log-entry system">Awaiting arXiv initialization...</div>
            </div>
        </div>
    </div>
</div>

<script>
    const tabUpload = document.getElementById('tabUpload');
    const tabArxiv = document.getElementById('tabArxiv');
    const uploadSection = document.getElementById('uploadSection');
    const arxivSection = document.getElementById('arxivSection');
    const layoutGrid = document.getElementById('layoutGrid');
    const logContent = document.getElementById('logContent');
    const logDot = document.getElementById('logDot');
    const fileInput = document.getElementById('pdfFile');
    const fileLabel = document.getElementById('fileLabel');

    let currentMode = 'upload';

    tabUpload.addEventListener('click', () => {
        currentMode = 'upload';
        tabUpload.classList.add('active');
        tabArxiv.classList.remove('active');
        uploadSection.classList.remove('hidden');
        arxivSection.classList.add('hidden');
        layoutGrid.classList.remove('show-log');
    });

    tabArxiv.addEventListener('click', () => {
        currentMode = 'arxiv';
        tabArxiv.classList.add('active');
        tabUpload.classList.remove('active');
        arxivSection.classList.remove('hidden');
        uploadSection.classList.add('hidden');
        layoutGrid.classList.add('show-log');
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            fileLabel.textContent = e.target.files[0].name;
        } else {
            fileLabel.textContent = "Choose a PDF file...";
        }
    });

    function showStatus(msg, type) {
        const s = document.getElementById('status');
        s.textContent = msg;
        s.className = 'status-' + type;
        s.style.display = 'block';
    }
    
    function logMessage(msg, type = '') {
        const div = document.createElement('div');
        div.className = 'log-entry ' + type;
        div.textContent = `> ${msg}`;
        logContent.appendChild(div);
        logContent.scrollTop = logContent.scrollHeight;
    }
    
    function setLogState(state) {
        logDot.className = 'status-dot ' + state;
    }

    document.getElementById('convertForm').addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const btn = document.getElementById('submitBtn');
        const apiKey = document.getElementById('apiKey').value;
        btn.disabled = true;
        btn.textContent = 'Processing...';
        showStatus('Working...', 'info');

        if (currentMode === 'upload') {
            if (fileInput.files.length === 0) {
                showStatus('Please select a PDF file.', 'error');
                btn.disabled = false;
                btn.textContent = 'Generate Notebook';
                return;
            }
            const formData = new FormData();
            formData.append('file', fileInput.files[0]);
            formData.append('api_key', apiKey);

            try {
                const response = await fetch('/convert', {
                    method: 'POST',
                    body: formData
                });
                
                if (!response.ok) {
                    let errMsg = 'Failed';
                    try { errMsg = (await response.json()).detail || errMsg; } catch(e){}
                    throw new Error(errMsg);
                }
                
                const blob = await response.blob();
                const url = window.URL.createObjectURL(blob);
                let filename = fileInput.files[0].name.replace('.pdf', '_tutorial.ipynb');
                
                const a = document.createElement('a');
                a.href = url;
                a.download = filename;
                document.body.appendChild(a);
                a.click();
                a.remove();
                
                showStatus('Success! Downloaded.', 'success');
            } catch (err) {
                showStatus(err.message, 'error');
            } finally {
                btn.disabled = false;
                btn.textContent = 'Generate Notebook';
            }
        } 
        else {
            const arxivVal = document.getElementById('arxivInput').value.trim();
            if (!arxivVal) {
                showStatus('Please enter an arXiv ID or URL.', 'error');
                btn.disabled = false;
                btn.textContent = 'Generate Notebook';
                return;
            }

            logContent.innerHTML = '';
            setLogState('idle');
            
            try {
                const response = await fetch('/convert-arxiv', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ arxiv_input: arxivVal, api_key: apiKey })
                });

                if (!response.ok) {
                    let errMsg = 'Failed';
                    try { errMsg = (await response.json()).detail || errMsg; } catch(e){}
                    throw new Error(errMsg);
                }

                setLogState('active');

                const reader = response.body.getReader();
                const decoder = new TextDecoder('utf-8');
                let buffer = '';
                
                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    
                    buffer += decoder.decode(value, { stream: true });
                    const lines = buffer.split('\n');
                    buffer = lines.pop(); // keep remainder
                    
                    for (const line of lines) {
                        if (!line.trim()) continue;
                        const data = JSON.parse(line);
                        
                        if (data.event === 'log') {
                            logMessage(data.msg, data.type);
                        } else if (data.event === 'error') {
                            logMessage(data.msg, 'error');
                            setLogState('error');
                            throw new Error(data.msg);
                        } else if (data.event === 'complete') {
                            const nbJsonStr = JSON.stringify(data.notebook_json, null, 2);
                            const blob = new Blob([nbJsonStr], { type: 'application/x-ipynb+json' });
                            const url = window.URL.createObjectURL(blob);
                            const a = document.createElement('a');
                            a.href = url;
                            a.download = data.filename;
                            document.body.appendChild(a);
                            a.click();
                            a.remove();
                            
                            showStatus('Success! Notebook downloaded.', 'success');
                            setLogState('idle');
                            logMessage('Complete.', 'success');
                        }
                    }
                }
            } catch (err) {
                showStatus(err.message, 'error');
                setLogState('error');
            } finally {
                btn.disabled = false;
                btn.textContent = 'Generate Notebook';
            }
        }
    });
</script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
async def read_index():
    return HTMLResponse(content=INDEX_HTML_CONTENT)

# ---------------------------------------------------------
# Original PDF Upload Route
# ---------------------------------------------------------
@app.post("/convert")
async def convert_paper(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    api_key: str = Form(...)
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large. Maximum allowed size is 10MB.")
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    pdf_fd, pdf_path = tempfile.mkstemp(suffix=".pdf")
    os.close(pdf_fd)
    nb_fd, nb_path = tempfile.mkstemp(suffix=".ipynb")
    os.close(nb_fd)

    try:
        with open(pdf_path, "wb") as f:
            f.write(content)
        
        try:
            reader = PdfReader(pdf_path)
            text = ""
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
        except PdfReadError:
            raise HTTPException(status_code=400, detail="Invalid or corrupted PDF file.")

        if not text.strip():
            raise HTTPException(status_code=400, detail="Could not extract text from the PDF.")

        prompt = """You are an expert AI assistant that converts research papers into educational Jupyter Notebooks.
I will provide the text of a research paper. Read it and generate a tutorial structure. 
Respond strictly in JSON format matching this schema: 
{"cells": [{"cell_type": "markdown" | "code", "source": "string"}]}

CRITICAL REQUIREMENTS:
1. "markdown" cells must explain the paper section by section and include LaTeX equations.
2. "code" cells must contain ONLY raw, runnable Python code. 
   - NEVER wrap the source string in markdown fences (e.g. ```python or ```).
   - The string must be valid Python immediately ready for ast.parse().
3. Provide complete illustrative Python examples.
   - NEVER use unexplained placeholders like `...`, `pass`, `TODO`, or "rest of code".
   - The code must be fully implemented, self-contained, and syntactically correct.
   - Avoid runtime errors like float-valued slice indices (always use `//` for slice division, not `/`).
4. Clearly comment the code to indicate it is illustrative/generated, not the original author's exact implementation. Keep it simple and pedagogical."""
        max_chars = 150000 
        truncated_text = text[:max_chars]
        
        client = AsyncOpenAI(api_key=api_key)
        try:
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                response_format={ "type": "json_object" },
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": truncated_text}
                ]
            )
            response_text = response.choices[0].message.content
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Error communicating with OpenAI API: {str(e)}")

        try:
            data = json.loads(response_text)
        except json.JSONDecodeError:
            raise HTTPException(status_code=500, detail="Model returned invalid JSON format.")

        cells_data = data.get("cells", [])
        if not cells_data:
            raise HTTPException(status_code=500, detail="Model did not generate any notebook cells.")

        nb = nbf.v4.new_notebook()
        nb.metadata = {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"codemirror_mode": {"name": "ipython", "version": 3}, "file_extension": ".py", "mimetype": "text/x-python", "name": "python", "nbconvert_exporter": "python", "pygments_lexer": "ipython3", "version": "3.10.0"}
        }
        
        has_md, has_code = False, False
        for cell in cells_data:
            try:
                cell = clean_and_validate_cell(cell)
            except ValueError as e:
                # If a single cell fails hard, fail the generation (can also log and drop)
                raise HTTPException(status_code=500, detail=str(e))
                
            cell_type = cell.get("cell_type")
            source = cell.get("source", "")
            if cell_type == "markdown":
                nb.cells.append(nbf.v4.new_markdown_cell(source))
                has_md = True
            elif cell_type == "code":
                nb.cells.append(nbf.v4.new_code_cell(source))
                has_code = True
                
        if not has_md or not has_code:
            raise HTTPException(status_code=500, detail="Generated notebook must contain at least one markdown and one code cell.")
            
        nbf.validate(nb)
        
        with open(nb_path, "w", encoding="utf-8") as f:
            nbf.write(nb, f)

        background_tasks.add_task(cleanup_files, pdf_path, nb_path)
        
        filename_base = os.path.splitext(file.filename)[0]
        return FileResponse(
            path=nb_path,
            media_type="application/x-ipynb+json",
            filename=f"{filename_base}_tutorial.ipynb"
        )
    except HTTPException:
        cleanup_files(pdf_path, nb_path)
        raise
    except Exception as e:
        cleanup_files(pdf_path, nb_path)
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")


# ---------------------------------------------------------
# New ArXiv + MCP Route
# ---------------------------------------------------------
from pydantic import BaseModel
class ArxivRequest(BaseModel):
    arxiv_input: str
    api_key: str

def extract_arxiv_id(input_str: str) -> str:
    match = re.search(r'(\d{4}\.\d{4,5}(?:v\d+)?)', input_str)
    if match:
        return match.group(1)
    return None

@app.post("/convert-arxiv")
async def convert_arxiv_paper(req: ArxivRequest, request: Request):
    
    arxiv_id = extract_arxiv_id(req.arxiv_input)
    if not arxiv_id:
        raise HTTPException(status_code=400, detail="Invalid arXiv input. Could not extract a valid ID.")

    host = request.url.hostname
    port = request.url.port
    scheme = request.url.scheme
    if host == "testserver":
        base_url = "http://testserver"
    else:
        p = f":{port}" if port else ""
        base_url = f"{scheme}://{host}{p}"

    async def event_generator():
        def yield_log(msg, log_type=''):
            return json.dumps({"event": "log", "msg": msg, "type": log_type}) + "\n"

        pdf_path = None
        
        try:
            yield yield_log("Initializing HTTP MCP Client (stateless)...", "system")
            transport = ASGITransport(app=app)
            
            async with AsyncClient(transport=transport, base_url=base_url, follow_redirects=True) as client:
                mcp_url = f"{base_url}/api/mcp/"
                yield yield_log(f"Connecting to internal MCP server...", "system")
                
                async with streamable_http_client(mcp_url, http_client=client) as streams:
                    read_stream, write_stream, get_url = streams
                    
                    async with ClientSession(read_stream, write_stream, read_timeout_seconds=timedelta(seconds=15)) as session:
                        await session.initialize()
                        yield yield_log("MCP session initialized.", "success")
                        
                        yield yield_log("Calling tools/list...", "system")
                        tools = await session.list_tools()
                        tool_names = [t.name for t in tools.tools]
                        yield yield_log(f"Available tools: {tool_names}")
                        
                        yield yield_log(f"Calling resolve_arxiv_paper with arxiv_id={arxiv_id}...", "system")
                        tool_res = await session.call_tool("resolve_arxiv_paper", {"arxiv_id": arxiv_id})
                        if tool_res.isError:
                            raise Exception(f"Tool error: {tool_res.content}")
                        
                        res_text = tool_res.content[0].text
                        metadata = json.loads(res_text)
                        
                        pdf_url = metadata.get("pdf_url")
                        yield yield_log(f"Tool successful. Resolved PDF URL: {pdf_url}", "success")
            
            yield yield_log(f"Downloading PDF from {pdf_url} (max 10MB)...", "system")
            pdf_fd, pdf_path = tempfile.mkstemp(suffix=".pdf")
            os.close(pdf_fd)
            
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as dl_client:
                async with dl_client.stream("GET", pdf_url) as r:
                    r.raise_for_status()
                    cl = r.headers.get('Content-Length')
                    if cl and int(cl) > 10 * 1024 * 1024:
                        raise Exception("PDF exceeds 10MB limit.")
                        
                    downloaded = 0
                    with open(pdf_path, 'wb') as f:
                        async for chunk in r.aiter_bytes(chunk_size=8192):
                            downloaded += len(chunk)
                            if downloaded > 10 * 1024 * 1024:
                                raise Exception("PDF exceeds 10MB limit during stream.")
                            f.write(chunk)
                            
            yield yield_log(f"PDF downloaded successfully ({downloaded / 1024 / 1024:.2f} MB).", "success")
            
            yield yield_log("Extracting text from PDF via pypdf...", "system")
            reader = PdfReader(pdf_path)
            text = ""
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
                    
            if not text.strip():
                raise Exception("Could not extract text from the PDF. Scanned without OCR?")
                
            yield yield_log("Text extraction complete. Preparing LLM prompt...", "success")
            
            prompt = """You are an expert AI assistant that converts research papers into educational Jupyter Notebooks.
I will provide the text of a research paper. Read it and generate a tutorial structure. 
Respond strictly in JSON format matching this schema: 
{"cells": [{"cell_type": "markdown" | "code", "source": "string"}]}

CRITICAL REQUIREMENTS:
1. "markdown" cells must explain the paper section by section and include LaTeX equations.
2. "code" cells must contain ONLY raw, runnable Python code. 
   - NEVER wrap the source string in markdown fences (e.g. ```python or ```).
   - The string must be valid Python immediately ready for ast.parse().
3. Provide complete illustrative Python examples.
   - NEVER use unexplained placeholders like `...`, `pass`, `TODO`, or "rest of code".
   - The code must be fully implemented, self-contained, and syntactically correct.
   - Avoid runtime errors like float-valued slice indices (always use `//` for slice division, not `/`).
4. Clearly comment the code to indicate it is illustrative/generated, not the original author's exact implementation. Keep it simple and pedagogical."""
            max_chars = 150000 
            truncated_text = text[:max_chars]
            
            yield yield_log("Calling OpenAI GPT-4o-mini...", "system")
            ai_client = AsyncOpenAI(api_key=req.api_key)
            ai_response = await ai_client.chat.completions.create(
                model="gpt-4o-mini",
                response_format={ "type": "json_object" },
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": truncated_text}
                ]
            )
            response_text = ai_response.choices[0].message.content
            yield yield_log("OpenAI generation complete.", "success")
            
            yield yield_log("Constructing notebook payload...", "system")
            data = json.loads(response_text)
            cells_data = data.get("cells", [])
            
            nb = nbf.v4.new_notebook()
            nb.metadata = {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"codemirror_mode": {"name": "ipython", "version": 3}, "file_extension": ".py", "mimetype": "text/x-python", "name": "python", "nbconvert_exporter": "python", "pygments_lexer": "ipython3", "version": "3.10.0"}
            }
            
            has_md, has_code = False, False
            for cell in cells_data:
                cell = clean_and_validate_cell(cell)
                cell_type = cell.get("cell_type")
                source = cell.get("source", "")
                if cell_type == "markdown":
                    nb.cells.append(nbf.v4.new_markdown_cell(source))
                    has_md = True
                elif cell_type == "code":
                    nb.cells.append(nbf.v4.new_code_cell(source))
                    has_code = True
                    
            if not has_md or not has_code:
                raise ValueError("Generated notebook must contain at least one markdown and one code cell.")
                
            nbf.validate(nb)
            
            yield yield_log("Finalizing download...", "success")
            
            yield json.dumps({
                "event": "complete",
                "notebook_json": nb,
                "filename": f"{arxiv_id}_tutorial.ipynb"
            }) + "\n"

        except Exception as e:
            err_msg = str(e)
            yield json.dumps({"event": "error", "msg": f"Error: {err_msg}"}) + "\n"
        finally:
            cleanup_files(pdf_path)

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")

impordt os
import json
import tempfile
import nbformat as nbf
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from openai import AsyncOpenAI
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, HTMLResponse

app = FastAPI(title="AI Paper to Notebook")
# Vercel needs "app" available at the top level for WSGI/ASGI apps.

def cleanup_files(*filepaths):
    """Utility to safely delete temporary files after request completion."""
    for filepath in filepaths:
        if filepath and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass

INDEX_HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Paper to Notebook Converter</title>
    <style>
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: #f4f7f6;
            color: #333;
            max-width: 600px;
            margin: 40px auto;
            padding: 20px;
        }
        .container {
            background-color: #fff;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        h1 {
            font-size: 24px;
            margin-bottom: 20px;
            text-align: center;
        }
        label {
            display: block;
            margin-bottom: 8px;
            font-weight: bold;
        }
        input[type="file"], input[type="password"] {
            width: 100%;
            padding: 10px;
            margin-bottom: 20px;
            border: 1px solid #ccc;
            border-radius: 4px;
            box-sizing: border-box;
        }
        button {
            width: 100%;
            padding: 12px;
            background-color: #0066cc;
            color: white;
            border: none;
            border-radius: 4px;
            font-size: 16px;
            cursor: pointer;
            transition: background-color 0.2s;
        }
        button:hover {
            background-color: #005bb5;
        }
        button:disabled {
            background-color: #999;
            cursor: not-allowed;
        }
        #status {
            margin-top: 20px;
            padding: 10px;
            border-radius: 4px;
            display: none;
        }
        .error {
            background-color: #fee;
            color: #c00;
            border: 1px solid #fcc;
        }
        .success {
            background-color: #efe;
            color: #0c0;
            border: 1px solid #cfc;
        }
        .info {
            background-color: #eef;
            color: #00c;
            border: 1px solid #ccf;
        }
        .spinner {
            display: inline-block;
            width: 16px;
            height: 16px;
            border: 2px solid rgba(255,255,255,0.3);
            border-radius: 50%;
            border-top-color: #fff;
            animation: spin 1s ease-in-out infinite;
            margin-right: 8px;
            vertical-align: middle;
        }
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Paper to Notebook</h1>
        <form id="convertForm">
            <label for="pdfFile">Research Paper (PDF):</label>
            <input type="file" id="pdfFile" name="file" accept="application/pdf" required>

            <label for="apiKey">OpenAI API Key:</label>
            <input type="password" id="apiKey" name="api_key" placeholder="sk-..." required>

            <button type="submit" id="submitBtn">Convert</button>
        </form>
        <div id="status"></div>
    </div>

    <script>
        document.getElementById('convertForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const form = e.target;
            const btn = document.getElementById('submitBtn');
            const status = document.getElementById('status');
            
            const fileInput = document.getElementById('pdfFile');
            
            if (fileInput.files.length === 0) {
                showStatus('Please select a PDF file.', 'error');
                return;
            }
            
            const file = fileInput.files[0];
            if (file.size > 10 * 1024 * 1024) {
                showStatus('File is too large. Max size is 10MB.', 'error');
                return;
            }

            const formData = new FormData();
            formData.append('file', file);
            formData.append('api_key', document.getElementById('apiKey').value);

            btn.disabled = true;
            btn.innerHTML = '<div class="spinner"></div> Processing...';
            showStatus('Extracting text and generating tutorial. This may take a minute...', 'info');

            try {
                const response = await fetch('/convert', {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) {
                    let errorMessage = 'Conversion failed.';
                    try {
                        const errorData = await response.json();
                        errorMessage = errorData.detail || errorMessage;
                    } catch (e) {
                        errorMessage = response.statusText;
                    }
                    throw new Error(errorMessage);
                }

                const blob = await response.blob();
                const url = window.URL.createObjectURL(blob);
                
                // Get filename from header if available
                let filename = file.name.replace('.pdf', '_tutorial.ipynb');
                const disposition = response.headers.get('content-disposition');
                if (disposition && disposition.includes('filename=')) {
                    filename = disposition.split('filename=')[1].replace(/"/g, '');
                }

                const a = document.createElement('a');
                a.href = url;
                a.download = filename;
                document.body.appendChild(a);
                a.click();
                a.remove();
                window.URL.revokeObjectURL(url);

                showStatus('Notebook generated and downloaded successfully!', 'success');
            } catch (error) {
                showStatus(error.message, 'error');
            } finally {
                btn.disabled = false;
                btn.textContent = 'Convert';
            }
        });

        function showStatus(message, type) {
            const status = document.getElementById('status');
            status.textContent = message;
            status.className = type;
            status.style.display = 'block';
        }
    </script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
async def read_index():
    return HTMLResponse(content=INDEX_HTML_CONTENT)

@app.post("/convert")
async def convert_paper(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    api_key: str = Form(...)
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    # Read and check file size (limit to ~10MB for memory/processing sanity)
    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large. Maximum allowed size is 10MB.")
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Create temporary files
    pdf_fd, pdf_path = tempfile.mkstemp(suffix=".pdf")
    os.close(pdf_fd)
    
    nb_fd, nb_path = tempfile.mkstemp(suffix=".ipynb")
    os.close(nb_fd)

    try:
        # Save uploaded PDF to temp file
        with open(pdf_path, "wb") as f:
            f.write(content)
        
        # Extract text using pypdf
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
            raise HTTPException(status_code=400, detail="Could not extract text from the PDF. It might be scanned without OCR.")

        prompt = """You are an expert AI assistant that converts research papers into educational Jupyter Notebooks.
I will provide the text of a research paper. Read it and generate a tutorial structure. 
Respond strictly in JSON format matching this schema: 
{"cells": [{"cell_type": "markdown" | "code", "source": "string"}]}

Requirements for the content:
1. Explain the paper section by section using markdown.
2. Preserve and include important equations using LaTeX inside the markdown.
3. Provide illustrative Python code examples to explain the core methodology.
4. Clearly comment the code to indicate it is illustrative/generated, not the original author's exact implementation. Keep code simple and pedagogical.
"""
        # Truncate text to avoid hitting extreme token limits if the paper is huge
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

        # Parse the JSON response
        try:
            data = json.loads(response_text)
        except json.JSONDecodeError:
            raise HTTPException(status_code=500, detail="Model returned invalid JSON format.")

        cells_data = data.get("cells", [])
        if not cells_data:
            raise HTTPException(status_code=500, detail="Model did not generate any notebook cells.")

        # Build notebook
        nb = nbf.v4.new_notebook()
        for cell in cells_data:
            cell_type = cell.get("cell_type")
            source = cell.get("source", "")
            if cell_type == "markdown":
                nb.cells.append(nbf.v4.new_markdown_cell(source))
            elif cell_type == "code":
                nb.cells.append(nbf.v4.new_code_cell(source))
        
        with open(nb_path, "w", encoding="utf-8") as f:
            nbf.write(nb, f)

        # Schedule cleanup after response
        background_tasks.add_task(cleanup_files, pdf_path, nb_path)
        
        # Return notebook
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

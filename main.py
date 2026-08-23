impordt os
import json
import tempfile
import nbformat as nbf
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from openai import AsyncOpenAI
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="AI Paper to Notebook")
# Vercel needs "app" available at the top level for WSGI/ASGI apps.

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Mount static directory
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

def cleanup_files(*filepaths):
    """Utility to safely delete temporary files after request completion."""
    for filepath in filepaths:
        if filepath and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
        return f.read()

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

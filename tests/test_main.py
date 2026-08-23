import io
import json
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock, AsyncMock

from main import app

client = TestClient(app)

def test_read_index():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Paper to Notebook" in response.text

def test_convert_invalid_extension():
    response = client.post(
        "/convert",
        data={"api_key": "dummy_key"},
        files={"file": ("test.txt", b"some content", "text/plain")}
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Only PDF files are allowed"

def test_convert_missing_api_key():
    response = client.post(
        "/convert",
        files={"file": ("test.pdf", b"dummy pdf content", "application/pdf")}
    )
    assert response.status_code == 422 # Unprocessable Entity (missing form field)

def test_convert_empty_file():
    response = client.post(
        "/convert",
        data={"api_key": "dummy_key"},
        files={"file": ("test.pdf", b"", "application/pdf")}
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"]

def test_convert_large_file():
    large_content = b"0" * (11 * 1024 * 1024) # 11 MB
    response = client.post(
        "/convert",
        data={"api_key": "dummy_key"},
        files={"file": ("large.pdf", large_content, "application/pdf")}
    )
    assert response.status_code == 400
    assert "too large" in response.json()["detail"]

@patch("main.AsyncOpenAI")
@patch("main.PdfReader")
def test_convert_success(mock_pdf_reader, mock_async_openai):
    # Mock PDF extraction
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "Fake paper content about AI."
    mock_reader_instance = MagicMock()
    mock_reader_instance.pages = [mock_page]
    mock_pdf_reader.return_value = mock_reader_instance

    # Mock OpenAI response
    mock_message = MagicMock()
    fake_notebook = {
        "cells": [
            {"cell_type": "markdown", "source": "# Introduction\nFake paper content."},
            {"cell_type": "code", "source": "print('AI is cool')"}
        ]
    }
    mock_message.content = json.dumps(fake_notebook)
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    
    mock_client_instance = AsyncMock()
    mock_client_instance.chat.completions.create.return_value = mock_response
    mock_async_openai.return_value = mock_client_instance

    # Make the request
    fake_pdf = b"%PDF-1.4 fake pdf data"
    response = client.post(
        "/convert",
        data={"api_key": "fake_api_key"},
        files={"file": ("paper.pdf", fake_pdf, "application/pdf")}
    )
    
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/x-ipynb+json"
    
    # Verify notebook content
    notebook_data = response.json()
    assert "cells" in notebook_data
    assert len(notebook_data["cells"]) == 2
    
    source0 = "".join(notebook_data["cells"][0]["source"]) if isinstance(notebook_data["cells"][0]["source"], list) else notebook_data["cells"][0]["source"]
    source1 = "".join(notebook_data["cells"][1]["source"]) if isinstance(notebook_data["cells"][1]["source"], list) else notebook_data["cells"][1]["source"]
    
    assert source0 == "# Introduction\nFake paper content."
    assert source1 == "print('AI is cool')"

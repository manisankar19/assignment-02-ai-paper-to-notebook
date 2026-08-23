import pytest
import io
import json
import ast
import nbformat
from fastapi.testclient import TestClient
from api.index import app, clean_and_validate_cell

client = TestClient(app)

def test_clean_and_validate_cell_strip_fences():
    cell = {"cell_type": "code", "source": "```python\nprint('hello')\n```"}
    cleaned = clean_and_validate_cell(cell)
    assert cleaned["source"] == "print('hello')"

def test_clean_and_validate_cell_reject_placeholders():
    cell = {"cell_type": "code", "source": "def test():\n    # TODO\n    pass"}
    with pytest.raises(ValueError, match="Unacceptable placeholder"):
        clean_and_validate_cell(cell)

def test_clean_and_validate_cell_repair_float_slice():
    cell = {"cell_type": "code", "source": "a = [1,2,3]\nb = a[len(a)/2:]"}
    cleaned = clean_and_validate_cell(cell)
    assert "len(a)//2" in cleaned["source"]

def test_clean_and_validate_cell_reject_invalid_syntax():
    cell = {"cell_type": "code", "source": "def test()\n    print(hello)"}
    with pytest.raises(ValueError, match="Invalid Python syntax"):
        clean_and_validate_cell(cell)

@pytest.mark.asyncio
async def test_pdf_upload_workflow(mocker):
    mock_reader = mocker.patch("api.index.PdfReader")
    mock_page = mocker.MagicMock()
    mock_page.extract_text.return_value = "Fake PDF text"
    mock_reader.return_value.pages = [mock_page]

    class MockChoice:
        class MockMessage:
            content = json.dumps({
                "cells": [
                    {"cell_type": "markdown", "source": "# Test"},
                    {"cell_type": "code", "source": "```python\nprint(1)\n```"}
                ]
            })
        message = MockMessage()
        
    class MockResponse:
        choices = [MockChoice()]
        
    mock_openai = mocker.patch("api.index.AsyncOpenAI")
    mock_openai.return_value.chat.completions.create = mocker.AsyncMock(return_value=MockResponse())

    dummy_pdf = io.BytesIO(b"%PDF-1.4 dummy content")
    dummy_pdf.name = "test_paper.pdf"

    response = client.post(
        "/convert",
        files={"file": ("test_paper.pdf", dummy_pdf, "application/pdf")},
        data={"api_key": "fake"}
    )
    
    assert response.status_code == 200
    assert response.headers["content-disposition"].endswith(".ipynb\"")
    assert response.headers["content-type"] == "application/x-ipynb+json"
    
    nb_dict = response.json()
    nb = nbformat.from_dict(nb_dict)
    nbformat.validate(nb)
    
    cell_types = [c.cell_type for c in nb.cells]
    assert "markdown" in cell_types
    assert "code" in cell_types
    
    for c in nb.cells:
        if c.cell_type == "code":
            src = "".join(c.source) if isinstance(c.source, list) else c.source
            assert "```" not in src
            ast.parse(src)

@pytest.mark.asyncio
async def test_arxiv_workflow(mocker):
    mocker.patch("api.index.ASGITransport")
    
    class MockStreams:
        async def __aenter__(self): return [None, None, None]
        async def __aexit__(self, *args): pass
    mocker.patch("api.index.streamable_http_client", return_value=MockStreams())
    
    class MockClientSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def initialize(self): pass
        async def list_tools(self):
            class MockTools:
                tools = [mocker.MagicMock(name="resolve_arxiv_paper")]
            return MockTools()
        async def call_tool(self, name, args):
            class MockToolResult:
                isError = False
                class MockContent:
                    text = '{"pdf_url": "http://fake.com/fake.pdf"}'
                content = [MockContent()]
            return MockToolResult()
            
    mocker.patch("api.index.ClientSession", return_value=MockClientSession())
    
    class MockResponse:
        headers = {'Content-Length': '100'}
        def raise_for_status(self): pass
        async def aiter_bytes(self, chunk_size):
            yield b"%PDF-1.4 fake"
            
    class MockStream:
        async def __aenter__(self): return MockResponse()
        async def __aexit__(self, *args): pass
        
    class MockDownloadClient:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def stream(self, method, url): return MockStream()
        
    mocker.patch("httpx.AsyncClient", return_value=MockDownloadClient())
    
    mock_reader = mocker.patch("api.index.PdfReader")
    mock_page = mocker.MagicMock()
    mock_page.extract_text.return_value = "Fake PDF text"
    mock_reader.return_value.pages = [mock_page]
    
    class MockChoice:
        class MockMessage:
            content = json.dumps({
                "cells": [
                    {"cell_type": "markdown", "source": "# Test"},
                    {"cell_type": "code", "source": "a = [1,2]\nprint(a[len(a)/2:])"}
                ]
            })
        message = MockMessage()
        
    class MockAIResponse:
        choices = [MockChoice()]
        
    mock_openai = mocker.patch("api.index.AsyncOpenAI")
    mock_openai.return_value.chat.completions.create = mocker.AsyncMock(return_value=MockAIResponse())

    response = client.post("/convert-arxiv", json={
        "arxiv_input": "2403.03507",
        "api_key": "fake"
    })
    
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/x-ndjson"
    
    lines = response.text.strip().split('\n')
    complete_event = json.loads(lines[-1])
    
    assert complete_event["event"] == "complete"
    assert complete_event["filename"] == "2403.03507_tutorial.ipynb"
    
    nb_dict = complete_event["notebook_json"]
    nb = nbformat.from_dict(nb_dict)
    nbformat.validate(nb)
    
    cell_types = [c.cell_type for c in nb.cells]
    assert "markdown" in cell_types
    assert "code" in cell_types
    
    for c in nb.cells:
        if c.cell_type == "code":
            src = "".join(c.source) if isinstance(c.source, list) else c.source
            assert "len(a)//2" in src
            ast.parse(src)

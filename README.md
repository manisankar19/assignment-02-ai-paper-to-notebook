# AI Paper to Notebook

This application converts a research paper PDF into an educational Jupyter Notebook using Google Gemini. It generates a markdown-based tutorial section by section, including mathematical equations and illustrative Python examples.

## Setup

1. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Run the application:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

3. Open your browser and navigate to the printed URL (typically `http://localhost:8000`).

## Usage

1. Upload a research paper PDF.
2. Provide your Google Gemini API key.
3. Click "Convert". The application will process the PDF and download an `.ipynb` file.

**Note:** The API key is used strictly in-memory for the duration of the request. It is never logged, stored, or included in the generated notebook.

## Tests

Run the test suite using `pytest`:
```bash
pytest tests/
```

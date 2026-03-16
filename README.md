# face_API/update4

Simple Hugging Face classification demo (Flask backend + plain frontend).

## Setup

1. cd `c:\Users\harin\OneDrive\Documents\face_API\update4`
2. python -m venv venv
3. venv\\Scripts\\activate
4. pip install flask requests
5. setx HF_API_KEY "your_huggingface_api_key"
   - (or in PowerShell session: `$env:HF_API_KEY='your_huggingface_api_key'` )
6. python app.py
7. navigate to http://localhost:5000

## Quick test command

```bash
curl -X POST http://localhost:5000/api/classify \
  -H "Content-Type: application/json" \
  -d '{"mode":"text","model":"distilbert-base-uncased-finetuned-sst-2-english","data":"I loved this movie!"}'
```

## No-network JS local mode

Open `index.html` directly in browser, or serve via `python -m http.server`.

The UI now uses built-in JavaScript `localTextClassifier()` and does not require any API fetch or backend.

## Python direct client (optional)

`hf_client.py` is still available if you want local model inference using `transformers` (requires package install and model download once):

```bash
python hf_client.py
```

This prints a formatted sentiment prediction.

## Key fix for "Failed to fetch"

- Must run in browser via `http://localhost:5000` (not opening index.html directly via `file://`).
- CORS headers are set by Flask (`app.py`).

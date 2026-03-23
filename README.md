# Live Chat Summarizer
Real-time student chat summarizer using Facebook's BART model + sliding window approach.

## Setup

### 1. Clone / download the project
Place all files in a folder called `chat_summarizer/`.

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
> First install downloads the BART model (~1.6 GB). This only happens once.

### 4. Run the app
```bash
python app.py
```

### 5. Open in browser
```
http://localhost:5000
```

## How it works

| Component | Details |
|-----------|---------|
| Model | `facebook/bart-large-cnn` via HuggingFace Transformers |
| Approach | Sliding window (size=8, stride=4) |
| Backend | Flask (Python) |
| Frontend | Vanilla HTML/CSS/JS |

## Project structure
```
chat_summarizer/
├── app.py               # Flask backend + BART pipeline
├── requirements.txt     # Python dependencies
├── README.md
└── templates/
    └── index.html       # Frontend UI
```

## Troubleshooting

**Slow first run:** BART model is ~1.6 GB — download takes a few minutes once.

**CUDA / GPU:** If you have an Nvidia GPU, install the CUDA version of torch for faster inference:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

**Low RAM:** If you get memory errors, use the smaller model instead. In `app.py` line 10, change:
```python
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
# to:
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
```

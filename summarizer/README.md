# SummarizArena — Local Groq Setup Guide

## Folder Structure
```
artice/
├── app.py           ← Flask backend (Groq API proxy)
├── index.html       ← Frontend (open with Live Server)
├── requirements.txt ← Python dependencies
├── torun.txt        ← Quick start instructions
└── README.md        ← This file
```

## Setup (one time)

### 1. Get a Groq API Key
Go to https://console.groq.com → API Keys → Create Key

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set your API key

**Windows (PowerShell — recommended):**
```powershell
$env:GROQ_API_KEY="gsk-..."
```

**Windows (Command Prompt):**
```cmd
set GROQ_API_KEY=gsk-...
```

## Running the app

### Step 1 — Start the Flask server
```bash
python app.py
```
You should see:
```
✅ SummarizArena backend running at http://localhost:5000
   Model: llama-3.3-70b-versatile via Groq
```

### Step 2 — Open the frontend
Use **VS Code Live Server** on `index.html`:
- Right-click `index.html` → "Open with Live Server"
- Or install Live Server extension if needed

(Alternatively, double-click `index.html` to open in browser.)

### Step 3 — Use it!
1. Paste any article URL
2. Choose summarization styles (A vs B)
3. Click "Summarize →"
4. Compare outputs, vote on winner, view metrics/topics

## Tech Stack
- **Backend**: Flask + flask-cors + groq (Llama 3.3 70B)
- **Frontend**: Pure HTML/CSS/JavaScript (no build step)
- **Features**: Article chunking, dual-style comparison, auto-evaluation, topic extraction

## Troubleshooting
- **API Key Error**: Check `$env:GROQ_API_KEY` is set (restart terminal after setting).
- **Port 5000 busy**: Kill other processes or change `port` in app.py.
- **CORS issues**: Flask-CORS handles frontend requests automatically.

Enjoy the arena! 🥊


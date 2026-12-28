# VoiceVault

**Offline-First & Cloud-Ready Lecture & Meeting Intelligence Studio** — record Google Meet / browser tab audio or upload recordings to get timestamped transcripts, structured summaries, action items, study flashcards, and cross-session Hybrid RAG Q&A.

## Two Modes, One Codebase

| Mode | Transcription | Notes & Q&A | Auth |
| --- | --- | --- | --- |
| **Local Edge AI (default)** | `faster-whisper` (CPU INT8, 100% offline) | Local Ollama (`gemma4:e4b`) + `nomic-embed-text` RRF RAG | Off (1-click local) |
| **Hosted Web App / PWA** | Groq `whisper-large-v3-turbo` (free tier) | Groq (`llama-3.3-70b-versatile`) / Gemini fallback | On (per-user isolated accounts) |

---

## Quick Start (Local Offline on Windows/Mac)

```powershell
cd C:\Users\User\Projects\voicevault
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[whisper,dev]"

cd frontend
npm install
npm run build
cd ..

.\.venv\Scripts\uvicorn.exe voicevault.main:app --host 127.0.0.1 --port 8770
```

Open **http://127.0.0.1:8770** — click **Record Meet / Tab Audio** in Chrome/Edge (with *"Share tab audio"* toggled on) or drag & drop any audio/MP4 file.

---

## Hosting Free on Render (Share with Friends as an Installable PWA)

1. Push this repo to GitHub.
2. On [Render](https://render.com), click **New → Blueprint** (or **New → Web Service → Docker**) and connect `voicevault`.
3. Add a free **`GROQ_API_KEY`** from [console.groq.com](https://console.groq.com) (powers both fast Whisper transcription and LLM note/flashcard generation).
4. Share the live URL — your friends can click **Install App** in Chrome/Edge/Safari and each sign in to their own private vault!

## Tests & Lint
```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
```

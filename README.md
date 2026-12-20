---
title: Bangladesh Air Pollution News Chatbot
emoji: 🌫️
colorFrom: gray
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# Bangladesh Air Pollution News Chatbot

A web chat over **1,700 air-pollution news articles** from five Bangladeshi English newspapers (The Daily Star,
Dhaka Tribune, The Financial Express, The Business Standard, New Age), 2016–2025.

- **Counting questions** ("Which divisions receive the most coverage?", "Which pollution sources are mentioned
  most?") get **exact counts** over all articles with pandas — free and instant.
- **Other questions** ("What are the primary sources of air pollution in Dhaka?") are answered by an AI model from
  the 6–8 most relevant article passages, citing them as [1], [2] …; each answer lists the sources with links and
  short excerpts. The answer model is chosen by which key you provide:

  | Key in `.env` (or Space secret) | Answer model | Cost |
  |---|---|---|
  | `GEMINI_API_KEY` | Google Gemini Flash (chosen automatically) | **Free tier** (daily/minute limits) |
  | `GROQ_API_KEY` | Llama 70B-class via Groq (chosen automatically) | **Free tier** (daily/minute limits) |
  | `ANTHROPIC_API_KEY` | Claude `claude-opus-5-5` with built-in citations | Paid, ≈ $0.04 per answer |

  If several keys are present, the first in this order is used; `LLM_PROVIDER=gemini|groq|claude` forces one.
  `GEMINI_MODEL` / `GROQ_MODEL` can name a specific model.
- Optional **filters**: years, division, only places outside Dhaka. Short **follow-up questions** ("and the health
  effects?") use the previous question as context.

## Folder

The app lives in its own folder, separate from the data-collection project:

```
D:\bd-air-pollution-chatbot\
```

(The scraper, the full dataset, the reports and the Kaggle notebooks stay in `D:\bd-newspaper-dataset-collection\`.)

## Files

| File | What it is |
|---|---|
| `app.py` | The whole app: search, counting, AI answers, chat page |
| `requirements.txt` | Python packages |
| `data/News_articles_dataset.csv` | The dataset (copy of the final 1,700-article CSV) |
| `data/rag_index.npy` | Saved search index (rebuilt automatically if missing; ~15 min on CPU) |
| `.env` | **Your private API keys — never upload or share** |
| `.venv/` | Python environment with all packages installed (only on this computer) |
| `app_backup_before_ui.py`, `app_backup_before_retry.py` | Older versions of `app.py`, kept just in case |

## Run on your computer (Windows)

**1. Open PowerShell and go to the app folder:**

```powershell
cd D:\bd-air-pollution-chatbot
```

**2. Start the app:**

```powershell
.\.venv\Scripts\python.exe app.py
```

Wait until it prints `Running on local URL:  http://127.0.0.1:7860` (about 20–40 seconds the first time; it
loads the search model and the index).

**3. Open the chat:** go to **http://localhost:7860** in your browser.

**4. Stop it:** press **Ctrl+C** in the PowerShell window.

Notes:

- Keep the PowerShell window open while you use the chat — closing it stops the app.
- The line `Answer model provider: gemini` at start-up shows which AI model will answer.
- If the page says Google is overloaded, wait a minute and ask again. The app already retries and switches to
  backup Gemini models by itself, so a slow answer (up to ~2 minutes at busy times) is normal.
- If port 7860 is "already in use", the app is still running in another window — use that one or close it first.

### First-time setup (only on a new computer, or if `.venv` is missing)

```powershell
cd D:\bd-air-pollution-chatbot
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then put a key in a file named `.env` in the same folder, for example a free Gemini key:

```
GEMINI_API_KEY=your-key-here
```

**Getting a free key:** Gemini — aistudio.google.com → *Get API key* → *Create API key*. Groq — console.groq.com →
*API Keys* → *Create API Key*. No credit card is needed for either. Free tiers have request limits (check the
provider's page); when a limit is reached the app says so and still lists the relevant articles. Free-tier
providers may use requests to improve their services, so do not type private information.

## Publish online (Hugging Face Spaces, free hosting)

1. Create a free account at huggingface.co.
2. **New → Space**: name it (e.g. `bd-air-news-chat`), SDK **Gradio**, hardware **CPU basic (free)**, visibility
   **Private** (recommended — the article texts belong to the newspapers).
3. In the Space, **Files → Add file → Upload files**: upload `app.py`, `requirements.txt`, `README.md` and the
   `data` folder (`News_articles_dataset.csv`, `rag_index.npy`). **Do not upload `.env` or `.venv`.**
4. **Settings → Variables and secrets → New secret**: name `GEMINI_API_KEY` (or `GROQ_API_KEY` /
   `ANTHROPIC_API_KEY`), value = your key.
5. The Space builds automatically (a few minutes) and shows the chat. Share its link with people you add to the
   Space (or make it public later).

## Cost

- Counting answers: free.
- Gemini / Groq answers: free within the providers' free-tier limits.
- Claude answers: about **$0.04 per question** (≈5,000 input + ≈1,000 output tokens on `claude-opus-5-5`),
  charged to your Anthropic account. Watch usage at console.anthropic.com.

## Safety notes

- The API key is read from the environment or `.env`; it is never written in the code or shown in the app.
- If a key is ever exposed (pasted in a chat, uploaded by mistake), delete it in the Anthropic Console and create a
  new one, then update `.env` / the Space secret.
- With Claude: if a request is declined, the app automatically lets another Claude model answer instead
  (server-side fallback); if all decline, the user is asked to rephrase.
- With the free models, answers without any [n] source numbers get a warning note; always check the listed sources.

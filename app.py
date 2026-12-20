"""Bangladesh Air Pollution News Chatbot.

A web chat over 1,700 air-pollution news articles (5 Bangladeshi English newspapers, 2016-2025).
- Counting questions ("which ... most", "how many", "what share") -> exact counts over all articles (pandas).
- Content questions ("what", "why", "how") -> RAG: hybrid search finds the most relevant passages and an AI model
  writes the answer from them, citing [1], [2] ...

Answer model (set by which key is in .env / the environment, or by LLM_PROVIDER):
  GEMINI_API_KEY    -> Google Gemini (free tier)          [free]
  GROQ_API_KEY      -> Groq, open models such as Llama    [free]
  ANTHROPIC_API_KEY -> Claude (claude-opus-5-5)           [paid, best citations]

Run locally:  python app.py   then open http://localhost:7860
Needs:        data/News_articles_dataset.csv, data/rag_index.npy (built automatically if missing).
"""
import ast
import os
import re
import time
import string
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import requests
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

# ------------------------------------------------------------------------------------------------ settings
HERE = Path(__file__).resolve().parent
DATA_CSV = HERE / "data" / "News_articles_dataset.csv"
INDEX_FILE = HERE / "data" / "rag_index.npy"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CLAUDE_MODEL = "claude-opus-5-5"
CHUNK_WORDS, CHUNK_OVERLAP = 220, 40
TOP_K = 6

# API keys: environment variables (Hugging Face Secrets) or a local .env file - never written in the code
if (HERE / ".env").exists():
    for line in (HERE / ".env").read_text(encoding="utf-8").splitlines():
        name, sep, value = line.strip().partition("=")
        if sep and not name.startswith("#") and value.strip() and not os.environ.get(name.strip()):
            os.environ[name.strip()] = value.strip()

# Which answer model: LLM_PROVIDER=gemini|groq|claude, otherwise the first free key found, then Claude
PROVIDER = os.environ.get("LLM_PROVIDER", "").lower() or next(
    (p for p, var in (("gemini", "GEMINI_API_KEY"), ("groq", "GROQ_API_KEY"), ("claude", "ANTHROPIC_API_KEY"))
     if os.environ.get(var)), "none")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "")      # empty = choose the newest available "flash" model
GROQ_MODEL = os.environ.get("GROQ_MODEL", "")          # empty = choose a large available Llama model
if PROVIDER == "claude":
    import anthropic
    client = anthropic.Anthropic()
print(f"Answer model provider: {PROVIDER}")

# ------------------------------------------------------------------------------------------------ data
df = pd.read_csv(DATA_CSV, encoding="utf-8-sig", keep_default_na=False)
df["year"] = pd.to_datetime(df["date"]).dt.year
df["month"] = pd.to_datetime(df["date"]).dt.month
df["matches_dict"] = df["matches"].apply(lambda s: ast.literal_eval(s) if s else {})


def split_words(text, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    """Passages of about `size` words, keeping paragraphs together where possible."""
    chunks, cur = [], []
    for para in (p.split() for p in re.split(r"\n\s*\n", text) if p.strip()):
        if cur and len(cur) + len(para) > size:
            chunks.append(" ".join(cur))
            cur = cur[-overlap:]
        cur += para
        while len(cur) > size * 1.5:
            chunks.append(" ".join(cur[:size]))
            cur = cur[size - overlap:]
    return chunks + ([" ".join(cur)] if cur else [])


chunks = pd.DataFrame([
    {"heading": a.heading, "media": a.media, "date": a.date, "year": a.year, "city": a.city,
     "district": a.district, "division": a.division, "url": a.url, "text": passage}
    for a in df.itertuples() for passage in split_words(a.content)])

# ------------------------------------------------------------------------------------------------ search index
embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
embed_text = (chunks["heading"] + ". " + chunks["city"].str.title() + ". " + chunks["text"]).tolist()
if INDEX_FILE.exists() and np.load(INDEX_FILE, mmap_mode="r").shape[0] == len(chunks):
    vectors = np.load(INDEX_FILE)
else:
    print("Building the search index (first start only, a few minutes on CPU)...")
    vectors = embedder.encode(embed_text, batch_size=64, normalize_embeddings=True,
                              show_progress_bar=True, convert_to_numpy=True).astype("float32")
    np.save(INDEX_FILE, vectors)
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
tfidf_matrix = tfidf.fit_transform(embed_text)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def search(question, k=TOP_K, years=None, division=None, outside_dhaka=False):
    """Hybrid search: 70% meaning + 30% exact words; filters; one passage per story; no near-copies."""
    q = embedder.encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
    score = 0.7 * (vectors @ q)
    kw = (tfidf_matrix @ tfidf.transform([question]).T).toarray().ravel()
    if kw.max() > 0:
        score += 0.3 * kw / kw.max()
    mask = np.ones(len(chunks), bool)
    if years:
        mask &= chunks["year"].between(*years).to_numpy()
    if division:
        mask &= (chunks["division"] == division).to_numpy()
    if outside_dhaka:
        mask &= ((chunks["district"] != "") & (chunks["district"] != "dhaka")).to_numpy()
    score = np.where(mask, score, -np.inf)
    picked, stories, seen = [], set(), []
    for i in np.argsort(-score):
        if len(picked) == k or not np.isfinite(score[i]):
            break
        story = re.sub(r"\W+", " ", chunks.at[i, "heading"].lower())
        words = set(re.findall(r"\w+", chunks.at[i, "text"].lower()))
        if story in stories or any(len(words & w) / max(1, min(len(words), len(w))) > 0.6 for w in seen):
            continue
        stories.add(story)
        seen.append(words)
        picked.append(i)
    return chunks.loc[picked]


# ------------------------------------------------------------------------------------------------ exact counts
SOURCES = {"Brick kilns": ["brick kiln", "brickfield"], "Vehicles": ["vehicle emissions", "vehicular emissions"],
           "Dust": ["road dust", "construction dust"], "Burning": ["waste burning", "biomass burning"],
           "Industry": ["industrial emissions"], "Transboundary": ["transboundary pollution"]}
for s, kws in SOURCES.items():
    df[s] = df["matches_dict"].apply(lambda m, kws=kws: any(k in m for k in kws))
df["place"] = np.select([df["district"] == "dhaka", df["district"] != "", df["city"] != ""],
                        ["Dhaka district", "Rest of Bangladesh", "Foreign"], "No place")
pct = lambda t: (t * 100).round(1)


def q1():
    t = df.pivot_table(index="media", columns="year", values="url", aggfunc="count", fill_value=0)
    t["Total"] = t.sum(axis=1)
    return [t], f"{len(df):,} articles in total; most from {t['Total'].idxmax()} ({t['Total'].max()})."


def q2():
    located = df[df["district"] != ""]
    div = located["division"].str.title().value_counts().to_frame("articles")
    div["share %"] = pct(div["articles"] / div["articles"].sum())
    dist = located["district"].map(string.capwords).value_counts().head(10).to_frame("articles")
    return [div, dist], (f"{div.index[0]} division has {div['share %'].iloc[0]}% of articles located in a "
                         f"Bangladesh district; top districts: {dist.index[0]} ({dist['articles'].iloc[0]}), "
                         f"then {dist.index[1]} ({dist['articles'].iloc[1]}).")


def q3():
    t = pct(pd.crosstab(df["year"], df["place"], normalize="index"))
    t = t[[c for c in ["Dhaka district", "Rest of Bangladesh", "Foreign", "No place"] if c in t]]
    return [t], (f"The share of articles about Dhaka district went from {t['Dhaka district'].iloc[0]}% "
                 f"({t.index[0]}) to {t['Dhaka district'].iloc[-1]}% ({t.index[-1]}).")


def q4():
    m = df["month"].value_counts().sort_index().to_frame("articles")
    m.index = [pd.Timestamp(2020, i, 1).strftime("%b") for i in m.index]
    m["share %"] = pct(m["articles"] / m["articles"].sum())
    dry = df["month"].isin([11, 12, 1, 2, 3])
    by_paper = pct(pd.crosstab(df["media"], dry.map({True: "Dry season (Nov-Mar)", False: "Rest of year"}),
                               normalize="index"))
    return [m, by_paper], (f"The dry season (November-March) has {dry.mean():.0%} of all articles; the busiest "
                           f"month is {m['articles'].idxmax()} and the quietest {m['articles'].idxmin()}.")


def q5():
    total = df[list(SOURCES)].sum().sort_values(ascending=False).to_frame("articles")
    by_year = pct(df.groupby("year")[list(SOURCES)].mean()).T
    rising = (by_year.iloc[:, -3:].mean(axis=1) - by_year.iloc[:, :3].mean(axis=1)).idxmax()
    return [total, by_year], (f"{total.index[0]} are mentioned most ({total['articles'].iloc[0]} articles); "
                              f"the fastest-rising source between the first and last three years is {rising}. "
                              f"(Second table: % of each year's articles.)")


def q6():
    t = pct(df.groupby("media")[list(SOURCES)].mean())
    lead = "; ".join(f"{s}: {t[s].idxmax()}" for s in SOURCES)
    return [t], f"Newspaper giving the largest share of its articles to each source — {lead}. (Values in %.)"


COUNT_FUNCTIONS = {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4, "Q5": q5, "Q6": q6}
ASKS_TO_COUNT = re.compile(r"\bhow many\b|\bnumber of\b|\bwhich\b.*\b(most|least|more|fewer)\b|\bmost\b|"
                           r"\b(share|percent|percentage|proportion|count|trend)\b|\bchanged?\b.*\b(over|from|between)\b|"
                           r"\bper (year|month)\b|\b(more|less|higher|lower)\b.*\bthan\b", re.I)
ABOUT_COVERAGE = re.compile(r"\b(articles?|news|coverage|covered|mentions?|mentioned|publish(ed|es)?|"
                            r"writes?|wrote|written|focus(es|ed)?)\b", re.I)
TOPIC_RULES = [
    (r"(newspaper|media|paper).*(source|brick|kiln|vehicle|dust|burning|industr|transboundary)|"
     r"(source|brick|kiln|vehicle|dust|burning|industr|transboundary).*(newspaper|media|paper)", "Q6"),
    (r"source|brick|kiln|vehicle|dust|burning|industr|transboundary", "Q5"),
    (r"month|season|winter|monsoon|dry", "Q4"),
    (r"foreign|abroad|outside bangladesh|rest of bangladesh|share .*dhaka|dhaka.*(share|percent)|"
     r"(percent|percentage|proportion).*dhaka|dhaka.*(than|versus|vs|compared)|other places|rest of the country", "Q3"),
    (r"division|district|region|place|where|city|cities|area", "Q2"),
]


def route(question):
    """Counting question id (Q1-Q6), or None = answer with RAG + Claude."""
    if not (ASKS_TO_COUNT.search(question) and ABOUT_COVERAGE.search(question)):
        return None
    q = question.lower()
    return next((qid for pattern, qid in TOPIC_RULES if re.search(pattern, q)), "Q1")


def count_answer(qid):
    tables, finding = COUNT_FUNCTIONS[qid]()
    parts = [f"**Exact count over all {len(df):,} articles.** {finding}"]
    parts += [t.to_markdown() for t in tables]
    return "\n\n".join(parts)


# ------------------------------------------------------------------------------------------------ Claude answer
SYSTEM_PROMPT = (
    "You answer questions about how Bangladeshi English-language newspapers covered air pollution, using only "
    "the news-article passages provided as documents. Base every statement on those documents; if they do not "
    "contain the answer, say clearly that the retrieved articles do not cover it. Mention newspapers and dates "
    "when they matter. Write in clear English: one or two short paragraphs, or a few bullet points for lists. "
    "Do not add facts from outside the documents.")


def history_text(history, max_turns=4):
    """Earlier chat turns as plain text (for follow-up questions)."""
    msgs = []
    for h in history[-max_turns:]:
        role, content = (h.get("role"), h.get("content")) if isinstance(h, dict) else (None, None)
        if role in ("user", "assistant") and isinstance(content, str):
            msgs.append({"role": role, "content": re.split(r"\n\n\*\*Sources", content)[0][:2000]})
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    return msgs


def claude_answer(question, passages, history):
    docs = [{"type": "document",
             "source": {"type": "text", "media_type": "text/plain", "data": r.text},
             "title": f"{r.heading} — {r.media}, {r.date}",
             "context": f"Place discussed: {r.city.title() or 'not stated'}",
             "citations": {"enabled": True}} for r in passages.itertuples()]
    messages = history_text(history) + [
        {"role": "user", "content": docs + [{"type": "text", "text": question}]}]
    response = client.beta.messages.create(
        model=CLAUDE_MODEL, max_tokens=4000, system=SYSTEM_PROMPT, messages=messages,
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default")   # another model answers if one declines
    if response.stop_reason == "refusal":
        return "Sorry, this question could not be answered. Please rephrase it.", set()
    text, cited = "", set()
    for block in response.content:
        if block.type != "text":
            continue
        text += block.text
        nums = sorted({c.document_index + 1 for c in (block.citations or [])})
        if nums:
            text += "".join(f"[{n}]" for n in nums)
            cited.update(nums)
    u = response.usage
    print(f"[claude] {response.model} in={u.input_tokens} out={u.output_tokens}")
    return text.strip(), cited


# ------------------------------------------------------------------------------------------------ free answer models
FREE_RULES = ("Answer using ONLY the numbered sources. After each sentence put the number of the source it comes "
              "from in square brackets, e.g. [2]. If the sources do not answer the question, say so. "
              "Write plain text with Markdown bullets if useful; do not use LaTeX or math formatting.")


def tidy_citations(text, n_sources):
    """'[1, 2, 4]' / '[2-4]' -> '[1][2][4]'; returns the text and the set of valid cited numbers."""
    cited = set()

    def expand(m):
        nums = []
        for part in re.split(r"\s*,\s*", m.group(1)):
            a, _, b = part.partition("-") if "-" in part else part.partition("–")
            nums += list(range(int(a), int(b) + 1)) if b else [int(a)]
        nums = [n for n in nums if 1 <= n <= n_sources]
        cited.update(nums)
        return "".join(f"[{n}]" for n in nums)

    text = re.sub(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]", expand, text)
    # LaTeX leftovers such as $\text{PM}_{2.5}$ -> PM2.5
    text = re.sub(r"\$\\(?:text|mathrm)\{([^}]*)\}(?:_\{?([^}$]*)\}?)?\$", lambda m: m.group(1) + (m.group(2) or ""), text)
    return text, cited


def call_free_model(system, messages, max_tokens):
    """One request to Gemini or Groq. messages: [{'role': 'user'|'assistant', 'content': str}, ...]"""
    if PROVIDER == "gemini":
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in messages]
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": max_tokens}}
        models = gemini_models()
        for i, model in enumerate(models):            # if the main model is overloaded, try the backups
            try:
                data = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                             {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, body, tries=2 if i == 0 else 1)
                break
            except (Busy, RateLimited):
                if i == len(models) - 1:
                    raise
                print(f"[backup] {model} unavailable, trying {models[i + 1]}")
        cand = (data.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
        return text, cand.get("finishReason", "unknown")
    data = _post("https://api.groq.com/openai/v1/chat/completions",
                 {"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
                 {"model": groq_model(), "messages": [{"role": "system", "content": system}] + messages,
                  "temperature": 0.2, "max_tokens": max_tokens})
    return data["choices"][0]["message"]["content"] or "", data["choices"][0].get("finish_reason", "")


def standalone_question(message, history):
    """Rewrite a short follow-up ('and the health effects?') into a complete question, using the last question."""
    last_user = next((h["content"] for h in reversed(history)
                      if isinstance(h, dict) and h.get("role") == "user" and isinstance(h.get("content"), str)), "")
    if not last_user:
        return message
    try:
        text, _ = call_free_model(
            "Rewrite the follow-up question as one complete, standalone question about the same topic. "
            "Reply with the question only.",
            [{"role": "user", "content": f"Previous question: {last_user}\nFollow-up question: {message}"}], 1024)
        text = text.strip().strip('"').splitlines()[0] if text.strip() else ""
        return text if 5 < len(text) < 300 else f"{last_user} {message}"
    except Exception:
        return f"{last_user} {message}"


class RateLimited(Exception):
    """The free tier's request limit was reached."""


def numbered_sources(passages):
    return "\n\n".join(
        f"[{n}] {r.heading}\nNewspaper: {r.media} | Date: {r.date} | Place: {r.city.title() or 'not stated'}\n{r.text}"
        for n, r in enumerate(passages.itertuples(), 1))


class Busy(Exception):
    """The provider is overloaded or having a temporary problem (HTTP 5xx) even after retries."""


def _post(url, headers, body, tries=2, timeout=45):
    """POST with retries: a busy server (500/502/503/504) or a timeout is retried once after 3 s."""
    for attempt in range(tries):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=timeout)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            status = type(e).__name__
        else:
            status = r.status_code
            if status not in (500, 502, 503, 504):
                if status == 429:
                    raise RateLimited()
                if status in (401, 403):
                    raise PermissionError("API key rejected")
                r.raise_for_status()
                return r.json()
        print(f"[busy] {status} from {url.split('/models/')[-1].split(':')[0]} (try {attempt + 1}/{tries})")
        if attempt < tries - 1:
            time.sleep(3)
    raise Busy(str(status))


_chosen = {}


def gemini_models():
    """Models to try, best first: GEMINI_MODEL if set, else the newest 'flash' model, then older/lighter flash
    models as backups for when the first one is overloaded."""
    if GEMINI_MODEL:
        return [GEMINI_MODEL]
    if "gemini" not in _chosen:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                         headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, params={"pageSize": 200}, timeout=30)
        r.raise_for_status()
        names = [m["name"].split("/", 1)[1] for m in r.json().get("models", [])
                 if "generateContent" in m.get("supportedGenerationMethods", [])]
        version = lambda n: ([float(x) for x in re.findall(r"\d+(?:\.\d+)?", n)[:1]] or [0.0])[0]
        plain = sorted([n for n in names if re.fullmatch(r"gemini-[\d.]+-flash", n)], key=version, reverse=True)
        lite = sorted([n for n in names if re.fullmatch(r"gemini-[\d.]+-flash-lite", n)], key=version, reverse=True)
        other = [n for n in names if "flash" in n and n not in plain + lite
                 and not re.search(r"image|tts|live|exp|preview|thinking|audio", n)]
        _chosen["gemini"] = (plain[:2] + lite[:1] + other[:1]) or names[:1]
        print("Gemini models (first = main, rest = backups):", _chosen["gemini"])
    return _chosen["gemini"]


def groq_model():
    """Use GROQ_MODEL if set, else a large available Llama model (70B-class preferred)."""
    if GROQ_MODEL:
        return GROQ_MODEL
    if "groq" not in _chosen:
        r = requests.get("https://api.groq.com/openai/v1/models",
                         headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}, timeout=30)
        r.raise_for_status()
        ids = [m["id"] for m in r.json().get("data", []) if m.get("active", True)]
        text = [i for i in ids if not re.search(r"whisper|guard|tts|vision|embed|prompt", i, re.I)]
        pref = [i for i in text if re.search(r"llama.*70b", i, re.I)] or [i for i in text if "llama" in i.lower()] or text
        _chosen["groq"] = sorted(pref)[-1]
        print("Groq model:", _chosen["groq"])
    return _chosen["groq"]


def free_answer(question, passages, history):
    """Gemini or Groq: same numbered-source prompt as the notebook; citations are the [n] the model writes."""
    user_text = f"Sources:\n\n{numbered_sources(passages)}\n\nQuestion: {question}\n\n{FREE_RULES}"
    text, reason = call_free_model(SYSTEM_PROMPT, history_text(history) + [{"role": "user", "content": user_text}],
                                   4096)
    if not text.strip():
        return f"No answer was returned (reason: {reason}). Please rephrase the question.", set()
    text, cited = tidy_citations(text, len(passages))
    return text.strip(), cited


def sources_markdown(passages, cited):
    lines = ["**Sources** (✓ = cited in the answer)"]
    for n, r in enumerate(passages.itertuples(), 1):
        excerpt = r.text[:160].rsplit(" ", 1)[0] + "…"
        mark = "✓" if n in cited else "·"
        lines.append(f"{mark} [{n}] [{r.heading}]({r.url}) — {r.media}, {r.date}  \n   _{excerpt}_")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ chat
YEAR_OPTIONS = {"All years": None, "2016–2018": (2016, 2018), "2019–2021": (2019, 2021), "2022–2025": (2022, 2025),
                **{str(y): (y, y) for y in range(2016, 2026)}}
DIVISIONS = ["All divisions", "Barishal", "Chattogram", "Dhaka", "Khulna", "Mymensingh", "Rajshahi", "Rangpur", "Sylhet"]


def chat(message, history, years_choice="All years", division_choice="All divisions", outside_dhaka=False):
    message = (message or "").strip()
    if not message:
        return "Please type a question."
    years = YEAR_OPTIONS.get(years_choice)
    division = None if division_choice == "All divisions" else division_choice.lower()
    filtered = bool(years or division or outside_dhaka)
    qid = None if filtered else route(message)
    if qid:
        return count_answer(qid)
    query = message                                   # short follow-ups ("and the health effects?")
    if history and len(message.split()) < 8:
        if PROVIDER in ("gemini", "groq"):
            query = standalone_question(message, history)   # rewritten into a complete question
            message = query
        else:
            last_user = next((h["content"] for h in reversed(history) if isinstance(h, dict)
                              and h.get("role") == "user" and isinstance(h.get("content"), str)), "")
            query = f"{last_user} {message}"
    passages = search(query, k=8 if filtered else TOP_K, years=years, division=division, outside_dhaka=outside_dhaka)
    if passages.empty:
        return "No articles match these filters. Try a wider year range or another division."
    sources = sources_markdown(passages, set())
    if PROVIDER == "none":
        return ("No answer model is set up: add GEMINI_API_KEY or GROQ_API_KEY (free) or ANTHROPIC_API_KEY to the "
                f".env file (see README). The most relevant articles are listed below.\n\n{sources}")
    try:
        if PROVIDER == "claude":
            answer, cited = claude_answer(message, passages, history)
        else:
            answer, cited = free_answer(message, passages, history)
    except RateLimited:
        return ("The free answer service's request limit was reached. Please wait a minute (or until tomorrow for the "
                f"daily limit) and try again. The most relevant articles are listed below.\n\n{sources}")
    except PermissionError:
        return f"The {PROVIDER} API key was rejected. Check the key in .env (see README)."
    except Busy:
        return ("The free answer service (Google) is overloaded right now - this happens at busy times and usually "
                "clears within a few minutes. Please ask again shortly. The most relevant articles are listed below."
                f"\n\n{sources}")
    except Exception as e:                            # network problems, service errors
        print("[error]", type(e).__name__, str(e)[:300])
        return f"The answer service is not reachable right now ({type(e).__name__}). Please try again.\n\n{sources}"
    if not cited:
        answer += "\n\n_Note: this answer has no source numbers - check the articles below before using it._"
    return f"{answer}\n\n{sources_markdown(passages, cited)}"


# ------------------------------------------------------------------------------------------------ web page
MODEL_NAME = {"gemini": "Google Gemini", "groq": "Llama via Groq", "claude": "Claude",
              "none": "no AI model set up"}.get(PROVIDER, PROVIDER)

COUNT_EXAMPLES = [
    "Which divisions receive the most coverage?",
    "Which pollution sources are mentioned most?",
    "In which months is air pollution covered most?",
    "How many articles did each newspaper publish per year?",
]
ASK_EXAMPLES = [
    "What are the primary sources of outdoor air pollution in Dhaka?",
    "What enforcement actions against illegal brick kilns have newspapers reported?",
    "How do newspapers explain the role of weather and transboundary pollution?",
    "What health risks of PM2.5 do the articles describe?",
    "What solutions do experts quoted in the newspapers propose?",
]

CSS = """
.gradio-container {max-width: 1280px !important; margin: 0 auto !important; padding: 12px 16px !important;}
footer {display: none !important;}
#header {padding: 4px 2px 8px 2px; border-bottom: 1px solid var(--border-color-primary); margin-bottom: 4px;}
#header h1 {font-size: 1.45rem; margin: 0 0 2px 0; font-weight: 700;}
#header p {margin: 0; color: var(--body-text-color-subdued); font-size: 0.92rem;}
.badges {display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px;}
.badge {font-size: 0.78rem; padding: 3px 10px; border-radius: 999px; background: var(--color-accent-soft);
        color: var(--body-text-color); border: 1px solid var(--border-color-primary);}
#sidebar {gap: 8px; max-height: calc(100vh - 190px); overflow-y: auto; overflow-x: hidden; padding-right: 4px;}
#sidebar .section-title {font-weight: 600; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.04em;
                         color: var(--body-text-color-subdued); margin: 6px 0 2px 2px;}
.example-btn button, button.example-btn {justify-content: flex-start !important; text-align: left !important;
                                          white-space: normal !important; font-size: 0.85rem !important;
                                          font-weight: 400 !important; line-height: 1.3 !important; min-height: 0 !important;
                                          padding: 7px 10px !important;}
#note {font-size: 0.78rem; color: var(--body-text-color-subdued); line-height: 1.4;}
#chatbot {height: calc(100vh - 295px) !important; min-height: 360px;}
#chatbot table {font-size: 0.85rem;}
#chatbot .message {font-size: 0.95rem; line-height: 1.55;}
#inputrow {align-items: stretch;}
@media (max-width: 900px) {
  #sidebar {max-height: none; overflow: visible;}
  #chatbot {height: 62vh !important; min-height: 320px;}
  #header h1 {font-size: 1.2rem;}
}
"""

with gr.Blocks(title="Bangladesh Air Pollution News Chatbot", fill_height=True) as demo:
    gr.HTML(f"""
    <div id="header">
      <h1>Bangladesh Air Pollution News Chatbot</h1>
      <p>Ask about how Bangladeshi newspapers covered air pollution. Counting questions get exact numbers;
         other questions are answered from the most relevant articles, with links to the sources.</p>
      <div class="badges">
        <span class="badge">📰 {len(df):,} articles</span>
        <span class="badge">🗞️ 5 newspapers</span>
        <span class="badge">📅 2016–2025</span>
        <span class="badge">🤖 Answers: {MODEL_NAME}</span>
      </div>
    </div>""")

    with gr.Row(equal_height=False):
        # ---------------- chat (main column)
        with gr.Column(scale=3, min_width=360):
            chatbot = gr.Chatbot(
                elem_id="chatbot", show_label=False, autoscroll=True, render_markdown=True,
                buttons=["copy"],
                placeholder="### Ask a question about the news coverage\nType below or pick an example question.")
            with gr.Row(elem_id="inputrow"):
                box = gr.Textbox(placeholder="e.g. What did newspapers report about brick kilns in Narayanganj?",
                                 show_label=False, lines=1, max_lines=4, scale=6, container=False, autofocus=True)
                send = gr.Button("Send", variant="primary", scale=1, min_width=80)
                clear = gr.Button("Clear", variant="secondary", scale=1, min_width=80)

        # ---------------- sidebar
        with gr.Column(scale=1, min_width=270, elem_id="sidebar"):
            gr.HTML('<div class="section-title">Filters (optional)</div>')
            years_dd = gr.Dropdown(list(YEAR_OPTIONS), value="All years", label="Years", container=True)
            division_dd = gr.Dropdown(DIVISIONS, value="All divisions", label="Division")
            outside_cb = gr.Checkbox(value=False, label="Only places outside Dhaka")
            gr.HTML('<div class="section-title">Exact counts</div>')
            count_btns = [gr.Button(q, size="sm", elem_classes="example-btn") for q in COUNT_EXAMPLES]
            gr.HTML('<div class="section-title">Ask the articles</div>')
            ask_btns = [gr.Button(q, size="sm", elem_classes="example-btn") for q in ASK_EXAMPLES]
            gr.HTML('<div id="note">Answers describe what newspapers reported. Check the linked sources before '
                    'citing them. Filters apply to article questions.</div>')

    # ---------------- behaviour
    def respond(message, history, years_choice, division_choice, outside):
        message = (message or "").strip()
        history = list(history or [])
        if not message:
            yield history, ""
            return
        history = history + [{"role": "user", "content": message}]
        yield history + [{"role": "assistant", "content": "_Searching the articles…_"}], ""
        answer = chat(message, history[:-1], years_choice, division_choice, outside)
        yield history + [{"role": "assistant", "content": answer}], ""

    inputs = [box, chatbot, years_dd, division_dd, outside_cb]
    box.submit(respond, inputs, [chatbot, box])
    send.click(respond, inputs, [chatbot, box])
    clear.click(lambda: ([], ""), None, [chatbot, box])
    for b in count_btns + ask_btns:
        b.click(lambda q: q, b, box).then(respond, inputs, [chatbot, box])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="teal", secondary_hue="slate",
                                     font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]),
                css=CSS)

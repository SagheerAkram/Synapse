import os
import re
import requests
from collections import Counter
from urllib.parse import urlparse
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# ---------------- ENV SETUP ---------------- #
load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

try:
    import google.generativeai as genai
except ImportError:
    genai = None

# ---------------- GEMINI CONFIG ---------------- #
if genai and GEMINI_KEY:
    try:
        genai.configure(api_key=GEMINI_KEY)
        print("✅ Gemini API key loaded successfully.")
    except Exception as e:
        print(f"⚠️ Failed to configure Gemini: {e}")
else:
    print("⚠️ Gemini key not found or google-generativeai not installed. Using offline summarizer.")


# ---------------- STOPWORDS ---------------- #
STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for
from further had has have having he her here hers herself him himself his how i if in
into is it its itself just me more most my myself no nor not of off on once only or
other our ours ourselves out over own same she should so some such than that the their
theirs them themselves then there these they this those through to too under until up
very was we were what when where which while who whom why with you your yours yourself
yourselves
""".split())


# ---------------- HELPER FUNCTIONS ---------------- #
def _sentences(text):
    """Split text into sentences."""
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]


def _words(text):
    """Extract lowercase words."""
    return re.findall(r"[A-Za-z']+", text.lower())


def _offline_summary(text: str, n_sentences: int = 3):
    """Fallback summarizer when no API is available."""
    sentences = _sentences(text)
    if len(sentences) <= n_sentences:
        return " ".join(sentences)

    words = [w for w in _words(text) if w not in STOPWORDS and len(w) > 2]
    freqs = Counter(words)
    scored = [(sum(freqs.get(w, 0) for w in _words(s)), s) for s in sentences]
    top = sorted(scored, key=lambda x: x[0], reverse=True)[:n_sentences]
    order = {s: i for i, s in enumerate(sentences)}
    return " ".join([s for _, s in sorted(top, key=lambda x: order[x[1]])])


def _looks_like_url(x):
    """Check if string looks like a URL."""
    try:
        p = urlparse(x)
        return p.scheme in ("http", "https") and bool(p.netloc)
    except Exception:
        return False


def load_text_from_url(url: str):
    """Extract readable text from a webpage."""
    headers = {"User-Agent": "SynapseSummarizer/0.1"}
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "lxml")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "form"]):
        tag.decompose()
    main = soup.find(["article", "main"]) or soup.body or soup
    text = main.get_text(separator=" ", strip=True)
    return re.sub(r"\s+", " ", text)


def get_text(source: str):
    """Load text from raw input, file, or URL."""
    if os.path.exists(source):
        with open(source, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    if _looks_like_url(source):
        return load_text_from_url(source)
    return source


# ---------------- SUMMARIZER ---------------- #
def _get_supported_model():
    """Try available Gemini models automatically."""
    preferred = ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-1.0-pro", "gemini-pro"]
    if not genai:
        return None

    try:
        models = [m.name for m in genai.list_models()]
        for m in preferred:
            if any(m in model for model in models):
                return m
    except Exception:
        pass
    return preferred[-1]  # fallback to gemini-pro


def summarize_text(text: str, n_sentences: int = 3) -> str:
    """Use Gemini if available, otherwise fallback."""
    if genai and GEMINI_KEY:
        model_name = _get_supported_model()
        try:
            print(f"→ Using Gemini model: {model_name}")
            model = genai.GenerativeModel(model_name)
            prompt = f"Summarize this text clearly in {n_sentences} sentences:\n\n{text}"
            response = model.generate_content(prompt)

            if hasattr(response, "text") and response.text:
                return response.text.strip()
            else:
                print("→ Gemini returned no text, switching to offline mode.")
        except Exception as e:
            print(f"[Gemini error: {e}] Falling back to offline summary.")
    else:
        print("→ No Gemini key or library; using offline summarizer.")

    return _offline_summary(text, n_sentences)

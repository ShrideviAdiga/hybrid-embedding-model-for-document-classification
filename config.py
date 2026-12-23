"""
DocClassifier — central configuration.
Reads optional settings from environment variables / .env file so the
rest of the codebase never hardcodes secrets or paths.
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # python-dotenv is optional; env vars still work if set by the shell.
    pass

BASE_DIR = Path(__file__).resolve().parent

# ── LLM keys (all optional — app works fully offline without them) ──
# These are read from environment variables / a local .env file only —
# never exposed in the app's UI, so no key ever gets typed into a
# browser window or accidentally shared on someone else's screen.
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GROK_API_KEY = os.getenv("GROK_API_KEY", os.getenv("XAI_API_KEY", "")).strip()
GROK_MODEL = os.getenv("GROK_MODEL", "grok-2-latest").strip()

# ── Where classified files get physically copied to on the user's disk ──
# Uses "or" rather than getenv's own default param so that an *empty*
# value in .env (e.g. a blank "DOCCLASSIFIER_OUTPUT_DIR=" line, which is
# what .env.example ships with) still falls back to the real default
# instead of resolving to an empty/relative path.
DEFAULT_OUTPUT_DIR = os.getenv("DOCCLASSIFIER_OUTPUT_DIR", "").strip() or str(
    Path.home() / "Documents" / "DocClassifier_Organized"
)

# ── Categories the classifier supports ──
CATEGORIES = {
    "sports":     {"label": "Sports",        "icon": "⚽", "color": "#f59e0b"},
    "politics":   {"label": "Politics",      "icon": "🏛️", "color": "#ef4444"},
    "technology": {"label": "Technology",    "icon": "💻", "color": "#818cf8"},
    "business":   {"label": "Business",      "icon": "📈", "color": "#10b981"},
    "health":     {"label": "Health",        "icon": "🏥", "color": "#38bdf8"},
    "general":    {"label": "General Files", "icon": "📁", "color": "#9ca3af"},
}

# ── Languages supported end-to-end (detection + native keyword sets) ──
SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
}

KEYWORDS_PATH = BASE_DIR / "data" / "keywords_multilingual.json"

# Chunking parameters used by the RAG chat engine
CHAT_CHUNK_SIZE = 900       # characters per chunk
CHAT_CHUNK_OVERLAP = 150
CHAT_TOP_K = 4              # number of chunks retrieved per question

MAX_FILE_MB = 25

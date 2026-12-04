import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def get_setting(key: str, default: str = "") -> str:
    """Read a setting from environment variables, falling back to Streamlit secrets."""
    value = os.getenv(key)
    if value is not None:
        stripped = value.strip()
        if stripped:
            return stripped
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

        if get_script_run_ctx(suppress_warning=True) is None:
            return default
        import streamlit as st

        secret = st.secrets.get(key)
        if secret is not None:
            stripped = str(secret).strip()
            if stripped:
                return stripped
    except Exception:
        pass
    return default


WORKSPACE_DIR = (ROOT / get_setting("WORKSPACE_DIR", "workspace")).resolve()
SANDBOX_DIR = WORKSPACE_DIR / ".sandbox"
BACKUP_DIR = WORKSPACE_DIR / ".backups"
TRASH_DIR = WORKSPACE_DIR / ".trash"

DEFAULT_LLM_MODELS = {
    "agentrouter": "deepseek-v4.1-flash",
    "gemini": "gemini-3.1-flash-lite",
    "groq": "openai/gpt-oss-20b",
    "mistral": "mistral-small-latest",
    "openai": "gpt-4o-mini",
}
LLM_PROVIDER = get_setting("LLM_PROVIDER", "agentrouter").lower()
LLM_MODEL = get_setting("LLM_MODEL") or DEFAULT_LLM_MODELS.get(LLM_PROVIDER, "")
MAX_SQL_ATTEMPTS = 3
MAX_CLARIFY_ROUNDS = 3
MAX_REVISION_ROUNDS = 2
MAX_STEPS = 10
MAX_MODEL_CALLS = 30
MAX_RESULT_ROWS = 500
UI_TABLE_PREVIEW_ROWS = 200
DEFAULT_SAMPLE_ROWS = 10
MAX_SAMPLE_ROWS = 100
SANDBOX_TIMEOUT_SEC = 5.0
REAL_EXEC_TIMEOUT_SEC = 10.0
MAX_BACKUPS = 20
CONFIRM_ON = {"destructive"}

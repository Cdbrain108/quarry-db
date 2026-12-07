import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def get_setting(key: str, default: str = "") -> str:
    """Read a setting from environment variables, falling back to a default."""
    value = os.getenv(key)
    if value is not None:
        stripped = value.strip()
        if stripped:
            return stripped
    return default


WORKSPACE_DIR = (ROOT / get_setting("WORKSPACE_DIR", "workspace")).resolve()
SANDBOX_DIR = WORKSPACE_DIR / ".sandbox"
BACKUP_DIR = WORKSPACE_DIR / ".backups"
TRASH_DIR = WORKSPACE_DIR / ".trash"
OLAP_CACHE_DIR = WORKSPACE_DIR / ".olap_cache"
OLAP_CACHE_MIN_BYTES = 50 * 1024 * 1024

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
READ_QUERY_TIMEOUT_SEC = 30.0
REAL_EXEC_TIMEOUT_SEC = 10.0
FEDERATED_TIMEOUT_SEC = 10.0
MAX_BACKUPS = 20
BULK_WRITE_CONFIRM_THRESHOLD = 100
CONFIRM_ON = {"destructive"}

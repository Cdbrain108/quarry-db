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
MEMORY_DIR = WORKSPACE_DIR / ".memory"
OLAP_CACHE_MIN_BYTES = 50 * 1024 * 1024

DEFAULT_LLM_MODELS = {
    "agentrouter": "deepseek-v4.1-flash",
    "gemini": "gemini-3.5-flash-lite",
    "groq": "qwen/qwen3.8-27b",
    "inception": "mercury-3",
    "mistral": "mistral-small-latest",
    "openrouter": "nvidia/nemotron-3.5-lightning:free",
    "nvidia": "minimaxai/minimax-m3.1-flash",
    "cloudflare": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    "openai": "gpt-4o-mini",
}
DEFAULT_REASONING_MODELS = {
    "inception": "mercury-3",
    "groq": "openai/gpt-oss-120b",
    "gemini": "gemini-3-flash-preview",
    "nvidia": "minimaxai/minimax-m3.1-flash",
    "cloudflare": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    "mistral": "mistral-small-latest",
    "openrouter": "nvidia/nemotron-3.5-lightning:free",
    "openai": "gpt-5-mini",
}
LLM_PROVIDER = get_setting("LLM_PROVIDER", "agentrouter").lower()
LLM_MODEL = get_setting("LLM_MODEL") or DEFAULT_LLM_MODELS.get(LLM_PROVIDER, "")
MAX_SQL_ATTEMPTS = 3
MAX_CLARIFY_ROUNDS = 3
MAX_REVISION_ROUNDS = 2
MAX_STEPS = 10
MAX_MODEL_CALLS = 30
TURN_DEADLINE_SEC = float(get_setting("QUARRY_TURN_DEADLINE_SEC", "25.0"))
MAX_VALUE_INSPECTIONS_PER_TURN = 2
MAX_DATA_STATEMENTS_PER_TURN = 12
VALUE_INSPECTION_DEADLINE_SEC = 0.75
MAX_RESULT_ROWS = 500
CHAT_PREVIEW_ROWS = 6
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
RECEIPT_TABLE = '_quarry_commit_receipts'
AUTH_MODE = get_setting("QUARRY_AUTH_MODE", "local").lower()
DEMO_DATABASES = {
    name.strip().lower()
    for name in get_setting("QUARRY_DEMO_DATABASES", "retail_demo,tpch_sf1,movielens_32m").split(",")
    if name.strip()
}

NEW_FLOW = get_setting("QUARRY_NEW_FLOW", "1") == "1"


def front_door_mode() -> str:
    raw = get_setting("QUARRY_FRONT_DOOR", "off").strip().lower()
    return raw if raw in {"off", "shadow", "on"} else "off"


def inspection_caps() -> frozenset[str]:
    raw = get_setting("QUARRY_INSPECTION_CAPS", "")
    return frozenset(tok.strip().lower() for tok in raw.split(",") if tok.strip())

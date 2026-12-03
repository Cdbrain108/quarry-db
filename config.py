import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
WORKSPACE_DIR = (ROOT / os.getenv("WORKSPACE_DIR", "workspace")).resolve()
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
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "agentrouter").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip() or DEFAULT_LLM_MODELS.get(LLM_PROVIDER, "")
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

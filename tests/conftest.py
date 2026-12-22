import json
from collections import deque
from contextlib import closing
import sqlite3

import pytest

import config
from agent.schemas import ResponseResult
from agent.spec_schemas import Interpretation, TaskSpec
from db.manager import create_database


def v2_interp(question: str = "Interpret the user request", entity: str = "", *, confidence: str = "low") -> list:
    """Return dual-reader Interpretation stubs when QUARRY_NEW_FLOW is active."""
    if not config.NEW_FLOW:
        return []
    spec = TaskSpec(restated_request=question, entity=entity, confidence=confidence)
    return [Interpretation(reader="A", spec=spec), Interpretation(reader="B", spec=spec)]


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    from agent.key_pool import clear_cooldowns

    clear_cooldowns()
    for var in ("API_KEYS_FILE", "GROQ_API_KEYS", "GEMINI_API_KEYS", "INCEPTION_API_KEYS",
                "OPENROUTER_API_KEYS", "NVIDIA_API_KEYS", "MISTRAL_API_KEYS", "CLOUDFLARE_URL", "CLOUDFLARE_URLS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    # Tests provision and mutate disposable databases; mode-boundary tests override this explicitly.
    monkeypatch.setenv('DB_MODE', 'readwrite')
    monkeypatch.setenv('QUARRY_DEPLOYMENT', 'local')
    for setting in ("SANDBOX", "BACKUP", "TRASH"):
        monkeypatch.setattr(config, f"{setting}_DIR", tmp_path / (".backups" if setting == "BACKUP" else f".{setting.lower()}"))
    return tmp_path


@pytest.fixture
def school():
    path = create_database("school")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE students(id INTEGER PRIMARY KEY, name TEXT NOT NULL, roll_number INTEGER)")
        conn.executemany("INSERT INTO students VALUES (?, ?, ?)", [(1, "Ana", 50), (2, "Ben", 125), (3, "Cleo", 250)])
    return path


class ScriptedModel:
    def __init__(self, responses):
        self.responses = deque(responses)
        self.calls = []

    def with_structured_output(self, schema, **kwargs):
        return ScriptedCall(self, schema)


class ScriptedCall:
    def __init__(self, model, schema):
        self.model = model
        self.schema = schema

    def invoke(self, messages):
        self.model.calls.append((self.schema, json.loads(messages[-1][1])))
        if self.schema is ResponseResult:
            return ResponseResult(message="Completed the verified plan.")
        response = self.model.responses.popleft()
        assert isinstance(response, self.schema)
        return response


@pytest.fixture
def scripted_model():
    return ScriptedModel

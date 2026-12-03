import json
from collections import deque
from contextlib import closing
import sqlite3

import pytest

import config
from agent.schemas import ResponseResult
from db.manager import create_database


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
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

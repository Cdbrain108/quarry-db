"""Regression tests for P0-1 (multi-owner session restore) and P1-4 (durable SQLite SessionStore)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from web.session_store import SessionConflict, SessionStore, normalize_owner_id


def _make_fake_session(
    session_id: str,
    owner_id: str | None,
    title: str = "Chat",
    messages: list | None = None,
    run_history: list | None = None,
    pending: dict | None = None,
):
    return SimpleNamespace(
        session_id=session_id,
        thread_id=f"thread-{session_id}",
        owner_id=owner_id,
        allowed_dbs=None,
        title=title,
        backend="sqlite",
        active_db="retail_demo",
        selected_context={"retail_demo": ["orders", "products"]},
        messages=messages or [{"role": "user", "text": "Show tables"}],
        graph_messages=[{"role": "user", "content": "Show tables"}],
        pending=pending,
        last_turn_id="turn-1",
        last_run=(run_history[-1] if run_history else None),
        last_failed_run=None,
        run_history=run_history or [{"run_id": f"run-{session_id}", "validated_sql": ["SELECT 1"]}],
        confirmed_definitions=[],
        timings={"total_active_ms": 120.0},
        counters={"model_calls": 0},
        stop_reason="done",
        turn_counter=1,
        catalog_revision=1,
        updated_at=1700000000.0,
    )


class TestSessionPersistenceAndOwners(unittest.TestCase):
    def test_multi_owner_round_trip_and_long_firebase_owner_normalization(self):
        long_firebase_owner = "firebase:" + "a" * 80
        second_owner = "firebase:user_two_12345"
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / ".sessions.sqlite"
            store = SessionStore(db_path)

            s1 = _make_fake_session("sess-fb-long", long_firebase_owner, title="Long Firebase Chat")
            s2 = _make_fake_session(
                "sess-fb-two",
                second_owner,
                title="Second Owner Chat",
                pending={"type": "clarify", "questions": ["Which metric?"]},
            )
            s3 = _make_fake_session("sess-anon", None, title="Local Anonymous Chat")
            store.save(s1)
            store.save(s2)
            store.save(s3)

            # Simulate server restart with a fresh SessionStore instance on the same file.
            restarted = SessionStore(db_path)
            loaded = {row["session_id"]: row for row in restarted.load_all()}

            self.assertEqual(set(loaded.keys()), {"sess-fb-long", "sess-fb-two", "sess-anon"})
            self.assertEqual(loaded["sess-fb-long"]["owner_id"], normalize_owner_id(long_firebase_owner))
            self.assertEqual(len(loaded["sess-fb-long"]["owner_id"]), 64)
            self.assertEqual(loaded["sess-fb-two"]["pending"]["type"], "clarify")
            self.assertEqual(loaded["sess-fb-two"]["run_history"][0]["run_id"], "run-sess-fb-two")
            self.assertIsNone(loaded["sess-anon"]["owner_id"])

    def test_delete_removes_from_sqlite_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / ".sessions.sqlite"
            store = SessionStore(db_path)
            store.save(_make_fake_session("sess-del", "firebase:abc"))
            store.delete("sess-del", revision=1, owner_id='firebase:abc')
            self.assertEqual(store.load_all(), [])

    def test_stale_save_and_delete_conflict_without_resurrection(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / ".sessions.sqlite"
            store = SessionStore(db_path)
            first = _make_fake_session("sess-cas", "firebase:abc", title="First")
            store.save(first)
            self.assertEqual(first.store_revision, 1)

            stale_copy = _make_fake_session("sess-cas", "firebase:abc", title="Stale")
            with self.assertRaises(SessionConflict):
                store.save(stale_copy)

            first.title = "Second"
            store.save(first)
            self.assertEqual(first.store_revision, 2)
            with self.assertRaises(SessionConflict):
                store.delete("sess-cas", revision=1, owner_id="firebase:abc")
            self.assertEqual(len(store.load_all()), 1)
            self.assertEqual(store.load_all()[0]["title"], "Second")

            store.delete("sess-cas", revision=2, owner_id="firebase:abc")
            self.assertEqual(store.load_all(), [])
            with self.assertRaises(SessionConflict):
                store.save(first)

    def test_legacy_snapshot_import_normalizes_owners(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / ".sessions.sqlite"
            snap_path = Path(tmp) / "legacy_snapshot.json"
            snap_path.write_text(
                json.dumps(
                    {
                        "sessions": [
                            {
                                "id": "legacy-1",
                                "owner_id": "firebase:" + "x" * 70,
                                "title": "Imported Chat",
                                "messages": [{"role": "user", "text": "Hi"}],
                                "run_history": [{"run_id": "r1"}],
                            },
                            {
                                "id": "legacy-2",
                                "owner_id": "   ",
                                "title": "Blank Owner Chat",
                                "messages": [],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            store = SessionStore(db_path)
            count = store.import_snapshot_file(snap_path)
            self.assertEqual(count, 2)
            loaded = {row["session_id"]: row for row in store.load_all()}
            self.assertEqual(loaded["legacy-1"]["owner_id"], ("firebase:" + "x" * 70)[:64])
            self.assertIsNone(loaded["legacy-2"]["owner_id"])


if __name__ == "__main__":
    unittest.main()

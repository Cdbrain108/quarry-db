#!/usr/bin/env python3
"""One-command offline CI runner for Quarry DB (mode 1 + mode 0 + hygiene + frontend)."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SECRET_ASSIGNMENT_RE = re.compile(
    r"^[ \t]*[A-Z0-9_]+_API_KEY[ \t]*=[ \t]*(?![ \t]*(?:#.*)?$)(?!['\"]?(?:dummy|test|example|your[_-]|changeme|\$\{))(.+)$",
    re.MULTILINE,
)


def run_step(label: str, cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print(f"\n==> {label}")
    print("    $", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if res.returncode != 0:
        raise SystemExit(f"CI failed at step '{label}' (exit code {res.returncode}).")


def check_code_hygiene() -> None:
    print("\n==> Static hygiene checks (no DB-name literals, no committed secrets)")
    bad_literals: list[str] = []
    for folder in ("agent", "db", "web"):
        base = ROOT / folder
        if not base.exists():
            continue
        for path in base.rglob("*.py"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            rel = path.relative_to(ROOT).as_posix()
            for literal in ('movielens_32m', 'tpch_sf1', 'retail_demo'):
                if literal in text and (rel, literal) != ('db/demo.py', 'retail_demo'):
                    bad_literals.append(f'{rel}:{literal}')
    if bad_literals:
        raise SystemExit(f'Hardcoded benchmark database in app code: {bad_literals}')

    leaked_secrets: list[str] = []
    if (ROOT / '.git').exists():
        candidates = subprocess.run(['git', 'grep', '--cached', '-I', '-l', '-z', '-E',
                                     '^[[:blank:]]*[A-Z0-9_]+_API_KEY[[:blank:]]*='], cwd=ROOT, capture_output=True)
        if candidates.returncode not in (0, 1):
            raise SystemExit('Could not inspect the git index for API key assignments.')
        for raw_path in filter(None, candidates.stdout.split(b'\0')):
            rel = os.fsdecode(raw_path)
            blob = subprocess.check_output(['git', 'show', f':{rel}'], cwd=ROOT)
            if SECRET_ASSIGNMENT_RE.search(blob.decode('utf-8', errors='replace').replace('\r\n', '\n')):
                leaked_secrets.append(rel)
    if leaked_secrets:
        raise SystemExit(f"Potential API key literal found in: {leaked_secrets}")
    print("    Hygiene checks passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Quarry DB offline CI suite.")
    parser.add_argument("--skip-frontend", action="store_true", help="Skip frontend Vite build.")
    parser.add_argument("--skip-mode0", action="store_true", help="Skip QUARRY_NEW_FLOW=0 pytest pass.")
    args = parser.parse_args()

    base_env = os.environ.copy()
    for key in list(base_env):
        if key.endswith(('_API_KEY', '_API_KEYS')) or key in {'API_KEYS_FILE', 'CLOUDFLARE_URL', 'CLOUDFLARE_URLS'}:
            del base_env[key]
    base_env.update(PYTHON_DOTENV_DISABLED='1', DB_MODE='read', QUARRY_AUTH_MODE='local', QUARRY_DEPLOYMENT='local',
                    GEMINI_API_KEY='dummy-ci-key', LLM_PROVIDER='gemini', PYTHONUTF8='1')
    base_env["QUARRY_PERSIST_SESSIONS"] = "0"

    env_mode1 = {**base_env, "QUARRY_NEW_FLOW": "1"}
    run_step('dependency imports', [sys.executable, '-c', 'import langgraph.checkpoint.sqlite, langchain_core, duckdb, sqlglot, pydantic, fastapi'], env=base_env)
    tests = [sys.executable, '-m', 'pytest', 'tests', '-q']
    run_step('pytest (QUARRY_NEW_FLOW=1)', tests, env=env_mode1)
    run_step('durable application reviews', [sys.executable, '-m', 'pytest', '-q', 'tests/test_session_persistence.py',
             'tests/test_v26_1_hitl_durable.py', 'tests/test_review_recovery.py', 'tests/test_v26_1_olap_preflight.py'],
             env={**env_mode1, 'QUARRY_PERSIST_SESSIONS': '1'})
    run_step('classroom oracle', [sys.executable, '-m', 'evals.classroom_lab'], env=env_mode1)

    if not args.skip_mode0:
        env_mode0 = {**base_env, "QUARRY_NEW_FLOW": "0"}
        run_step('pytest (QUARRY_NEW_FLOW=0)', tests, env=env_mode0)

    check_code_hygiene()

    if not args.skip_frontend and (ROOT / "frontend" / "package.json").is_file():
        npm = shutil.which('npm.cmd' if os.name == 'nt' else 'npm')
        if not npm:
            raise SystemExit('npm is required for the frontend build.')
        run_step('frontend build', [npm, '--prefix', 'frontend', 'run', 'build'], env=base_env)

    if (ROOT / ".git").exists():
        run_step("git diff --check", ["git", "diff", "--check"], env=base_env)

    print("\nAll Quarry DB offline CI checks passed.")


if __name__ == "__main__":
    main()

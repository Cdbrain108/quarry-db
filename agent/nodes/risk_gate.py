from pathlib import Path
from time import time
from uuid import uuid4

from db.sandbox import retain_review_sandbox
from safety.guardians import evaluate_guardians


def risk_gate(state):
    updates = evaluate_guardians(state)
    if updates['risk'] == 'read' and not state.get('revision_requires_approval'):
        return {**updates, 'approval': 'pending'}
    expires = time() + 86400
    sandbox = state.get('sandbox_path')
    stamp = retain_review_sandbox(Path(sandbox), expires) if sandbox else None
    return {**updates, 'approval': 'pending', 'review_id': uuid4().hex, 'review_expires': expires,
            'review_sandbox_stamp': stamp, 'operation_id': None}

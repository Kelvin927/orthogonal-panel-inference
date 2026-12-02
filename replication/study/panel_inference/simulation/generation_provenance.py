"""Keep saved experiment provenance distinct from post-generation guard edits."""
from pathlib import Path
import hashlib
import json


def verify_generation_source(script: Path, recorded_digest: str) -> dict:
    """Accept exact generation bytes, or one explicit hash-bound transition.

    A transition is a reviewed source-version record, not an automatic proof
    that arbitrary edits preserve an estimator. Finite interface tests and
    fresh complete release reproduction are separate obligations.
    """
    current = hashlib.sha256(script.read_bytes()).hexdigest()
    if current == recorded_digest:
        return dict(current_source_is_generation_source=True,
                    generation_source_sha256=recorded_digest)
    record = json.loads((script.parent/"output/inference_guard_source_transition.json").read_text())
    transition = record["changes"][script.name]
    assert recorded_digest in {transition["generation_source_sha256"], transition.get("upstream_generation_source_sha256")}
    assert transition["current_source_sha256"] == current
    archive = script.parent/transition["archive"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == transition["generation_source_sha256"]
    return dict(current_source_is_generation_source=False,
                generation_source_sha256=recorded_digest,
                current_source_sha256=current,
                original_generation_source_preserved=True,
                saved_records_regenerated_with_current_source=False,
                transition=transition["change"])

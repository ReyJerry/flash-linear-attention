#!/usr/bin/env python3
"""CPU-only validation of the G control geometry and provenance manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


EXPECTED_DOC_COUNT = 7
EXPECTED_GLOBAL_TOKENS = 131072
EXPECTED_CONTEXT = 4096


def validate(manifest_path: Path) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if len(manifest.get("docs", {})) != EXPECTED_DOC_COUNT:
        raise AssertionError("the G manifest must bind all seven local MD files")
    contract = manifest["historical_g64_contract"]
    if contract["context"] != EXPECTED_CONTEXT:
        raise AssertionError(f"unexpected context {contract['context']}")
    if contract["global_batch_tokens"] != EXPECTED_GLOBAL_TOKENS:
        raise AssertionError(f"unexpected global batch {contract['global_batch_tokens']}")
    if contract["g64"] != {"key_dim": 64, "value_dim": 128}:
        raise AssertionError("G64 geometry mismatch")
    if contract["g128"] != {"heads": 4, "key_dim": 128, "value_dim": 256}:
        raise AssertionError("G128 geometry mismatch")
    if manifest.get("validation_status") != "pending_remote_checkpoint_provenance":
        raise AssertionError("validation status must remain provenance-aware")
    return {
        "status": "passed",
        "docs": len(manifest["docs"]),
        "controller_head": manifest["controller_head"],
        "dirty_paths": len(manifest.get("controller_dirty_paths", [])),
        "validation_status": manifest["validation_status"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.manifest), sort_keys=True))


if __name__ == "__main__":
    main()

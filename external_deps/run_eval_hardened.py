#!/usr/bin/env python3
"""Backwards-compatible re-export shim for `cs_auto_pipeline/proxy_harness.py`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PIPE_DIR = str(Path(__file__).resolve().parent.parent / "cs_auto_pipeline")
if _PIPE_DIR not in sys.path:
    sys.path.insert(0, _PIPE_DIR)

from proxy_harness import *  # noqa: F401,F403,E402
from proxy_harness import _flatten_text_blocks, _make_unified_diff_python  # noqa: F401,E402


def main() -> None:
    ap = argparse.ArgumentParser(
        description="RepoToTask isolated-container proxy harness (compat shim for cs_auto_pipeline/proxy_harness.py)."
    )
    ap.parse_args()
    print("Use `repototask eval --run-dir <run_dir>` or import `proxy_harness` via `config.load_harness()`.")


if __name__ == "__main__":
    main()

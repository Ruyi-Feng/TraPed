"""Build a TraPed dataset cache without starting model training."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from trapred.config import load_config
from trapred.data.dataset import build_cache


def main() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cache = build_cache(load_config(args.config), force=args.force)
    print(f"cache ready: {cache.resolve()}")


if __name__ == "__main__":
    main()

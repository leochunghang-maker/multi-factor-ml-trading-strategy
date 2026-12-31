"""Print and optionally write the simulated paper account status (results/paper/status.md).

    python scripts/paper_status.py                       # print Markdown, refresh status.md/status.json
    python scripts/paper_status.py --no-write            # read-only check without writing files
    python scripts/paper_status.py --no-write --json     # print the status payload as JSON only
    python scripts/paper_status.py --strict              # exit 1 if any active alert is ERROR
    python scripts/paper_status.py --root DIR            # inspect results/paper/ under DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.operations.paper_ops import PaperOpsPaths  # noqa: E402
from src.operations.paper_status import (  # noqa: E402
    build_paper_status,
    render_paper_status,
    write_paper_status,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strict", action="store_true", help="Exit 1 when an active alert is ERROR.")
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Check status without writing status.md or status.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the paper status payload as JSON to stdout.",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Checkout holding results/paper/ (default: current directory).",
    )
    args = parser.parse_args(argv)
    paths = PaperOpsPaths.for_root(args.root)
    status = build_paper_status(paths) if args.no_write else write_paper_status(paths)
    if args.json:
        print(json.dumps(status, indent=2, sort_keys=True, default=str))
    else:
        print(render_paper_status(status))
        if not args.no_write:
            print(f"Written to {paths.status_md} and {paths.status_json}")
    return 1 if args.strict and status["overall_status"] == "ERROR" else 0


if __name__ == "__main__":
    sys.exit(main())

"""Build and optionally write the weekly paper review (results/paper/reviews/weekly-<YYYY>-W<ww>.md/.json).

    python scripts/paper_weekly_review.py                         # current ISO week (UTC), write files
    python scripts/paper_weekly_review.py --week-of 2026-11-06
    python scripts/paper_weekly_review.py --no-write              # read-only preview without writing files
    python scripts/paper_weekly_review.py --no-write --json       # print the review payload as JSON only
    python scripts/paper_weekly_review.py --root DIR              # inspect results/paper/ under DIR

Without --no-write, the reviews of earlier ISO weeks since the account's first
completed run are rewritten too, so weeks without a run list their missed sessions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.operations.paper_ops import PaperOpsPaths  # noqa: E402
from src.operations.paper_review import (  # noqa: E402
    build_weekly_review,
    render_weekly_review,
    write_weekly_reviews,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--week-of", default=None, help="Any date inside the week (default today, UTC).")
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Build the weekly review without writing review files or rewriting earlier weeks.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the weekly review payload as JSON to stdout.",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Checkout holding results/paper/ (default: current directory).",
    )
    args = parser.parse_args(argv)
    paths = PaperOpsPaths.for_root(args.root)
    try:
        if args.no_write:
            review = build_weekly_review(paths, week_of=args.week_of)
            path = None
            earlier: list[Path] = []
        else:
            path, review, earlier = write_weekly_reviews(paths, week_of=args.week_of)
    except ValueError as exc:
        print(f"ERROR: invalid --week-of value {args.week_of!r}: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(review, indent=2, sort_keys=True, default=str))
    else:
        print(render_weekly_review(review))
        if path is not None:
            print(f"Written to {path} and {path.with_suffix('.json')}")
            if earlier:
                print(
                    f"Rewrote {len(earlier)} earlier weekly review(s): "
                    + ", ".join(p.stem.removeprefix("weekly-") for p in earlier)
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())

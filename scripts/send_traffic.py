"""Send real issues to /classify at a steady rate, so the dashboard shows live traffic.

Usage: uv run python scripts/send_traffic.py --rate 5 --duration 300
"""

import argparse
import random
import time
from collections import Counter
from pathlib import Path

import httpx2

from triagent.models.labels import load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--data", type=Path, default=Path("data/raw/issues_3y.jsonl"))
    parser.add_argument("--rate", type=float, default=5.0, help="Requests per second")
    parser.add_argument("--duration", type=float, default=300.0, help="Seconds to run")
    args = parser.parse_args()

    issues = load_jsonl(args.data)
    statuses: Counter[int | str] = Counter()
    deadline = time.monotonic() + args.duration
    print(f"Sending {args.rate}/s to {args.url}/classify for {args.duration:.0f}s (Ctrl+C stops)")
    with httpx2.Client(base_url=args.url, timeout=10) as client:
        try:
            while time.monotonic() < deadline:
                issue = random.choice(issues)
                body = (issue.body or "")[:65_536]
                try:
                    response = client.post("/classify", json={"title": issue.title, "body": body})
                    statuses[response.status_code] += 1
                except httpx2.HTTPError:
                    statuses["connection error"] += 1
                total = sum(statuses.values())
                if total % 50 == 0:
                    print(f"  {total} requests: {dict(statuses)}")
                time.sleep(1 / args.rate)
        except KeyboardInterrupt:
            pass
    print(f"Done: {dict(statuses)}")


if __name__ == "__main__":
    main()

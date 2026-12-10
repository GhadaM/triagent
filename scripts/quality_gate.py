"""CI quality gate: fail if the committed candidate model is worse than the champion.

Usage: uv run python scripts/quality_gate.py
"""

from triagent.models.quality import CANDIDATE_PATH, CHAMPION_PATH, check, load_metrics


def main() -> None:
    if not CANDIDATE_PATH.exists():
        print("No candidate metrics committed: nothing to check.")
        return
    if not CHAMPION_PATH.exists():
        print("No champion yet: the first promoted model sets the bar.")
        return
    result = check(load_metrics(CANDIDATE_PATH), load_metrics(CHAMPION_PATH))
    print(result.message)
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

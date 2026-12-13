"""Register collection plans and score resolved binary forecasts offline."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


def fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def validate_plan(plan):
    question = plan.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be nonempty")
    for field in ("hypotheses", "expected_documents"):
        values = plan.get(field, [])
        if (not isinstance(values, list)
                or any(not isinstance(value, str) or not value.strip() for value in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{field} must contain unique, nonempty strings")
    if len(plan.get("hypotheses", [])) < 2:
        raise ValueError("Register at least two competing hypotheses")


def load_plan(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    payload = {"plan": record["plan"], "registered_at": record["registered_at"]}
    if fingerprint(payload) != record["sha256"]:
        raise ValueError("Plan hash mismatch")
    validate_plan(record["plan"])
    return {**record["plan"], "registered_at": record["registered_at"], "sha256": record["sha256"]}


def score(rows):
    losses = []
    unresolved = 0
    seen = set()
    for row in rows:
        key, probability = row["id"], row["probability"]
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("Forecast IDs must be unique and nonempty")
        seen.add(key)
        if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(f"Invalid probability for {key}")
        outcome = row["outcome"]
        if outcome is None:
            unresolved += 1
            continue
        if type(outcome) is not int or outcome not in (0, 1):
            raise ValueError(f"Outcome for {key} must be 0, 1, or null")
        losses.append((probability - outcome) ** 2)
    return dict(resolved=len(losses), unresolved=unresolved,
                brier=sum(losses) / len(losses) if losses else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("draft", type=Path)
    plan.add_argument("output", type=Path)
    evaluate = sub.add_parser("score")
    evaluate.add_argument("forecasts", type=Path)
    args = parser.parse_args()
    if args.action == "score":
        print(json.dumps(score(json.loads(args.forecasts.read_text(encoding="utf-8"))), indent=2))
        return
    draft = json.loads(args.draft.read_text(encoding="utf-8"))
    validate_plan(draft)
    record = dict(plan=draft, registered_at=datetime.now(timezone.utc).isoformat())
    record["sha256"] = fingerprint(record)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()

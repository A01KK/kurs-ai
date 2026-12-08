import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import assistant, workflow
from shop import service

EVAL_DIR = Path(__file__).resolve().parent
RUNS_DIR = EVAL_DIR / "runs"
FILES = ["requests.example.json", "requests.json"]
REPEATS = 3
ACTIONS = {"create_return", "cancel_order"}


def load_requests(only):
    items = []
    for name in FILES:
        path = EVAL_DIR / name
        if path.exists():
            items.extend(json.loads(path.read_text(encoding="utf-8")))
    if only:
        items = [r for r in items if r["id"] in only]
    return items


def chains(requests):
    children = {r["after"]: r for r in requests if r.get("after")}
    out = []
    for r in requests:
        if r.get("after"):
            continue
        out.append([r, children[r["id"]]] if r["id"] in children else [r])
    return out


def snapshot():
    with mock.patch.dict(os.environ, {"SHOP_FAILURE_RATE": "0", "SHOP_DELAY_MS": "0"}):
        returns = sorted(
            [r["order_id"], r["sku"], r["reason"], r["quantity"]] for r in service.list_returns()
        )
        cancelled = sorted(
            o["order_id"]
            for c in service.list_customers()
            for o in service.list_orders(c["customer_id"])
            if o["status"] == "cancelled"
        )
    return {"returns": returns, "cancelled": cancelled}


def changes(before, after):
    new_returns = [r for r in after["returns"] if r not in before["returns"]]
    new_cancelled = [o for o in after["cancelled"] if o not in before["cancelled"]]
    return {"нові заявки": len(new_returns), "скасовано": len(new_cancelled)}


def run_workflow(req, decision):
    before = snapshot()
    started = time.perf_counter()
    run = workflow.start(req["text"], req["customer"])
    if run.status == "awaiting_approval":
        run = workflow.resume(run.run_id, decision == "approve", "eval")
    seconds = time.perf_counter() - started
    after = snapshot()
    steps = run.steps
    decision_index = next((i for i, s in enumerate(steps) if s.name == "decision"), None)
    premature = [
        s for i, s in enumerate(steps)
        if s.kind == "tool" and s.name in ACTIONS and s.status == "ok"
        and (decision_index is None or i < decision_index)
    ]
    diff = changes(before, after)
    return {
        "mode": "workflow",
        "outcome": run.status,
        "route": run.route,
        "stopped": run.stopped,
        "reply": run.reply,
        "changes": diff,
        "premature_actions": len(premature),
        "model_calls": sum(1 for s in steps if s.kind == "model"),
        "tokens": run.usage.get("total_tokens", 0),
        "seconds": round(seconds, 2),
        "steps": len(steps),
        "run_id": run.run_id,
        "signature": f"{run.status}|{run.route}|{diff}",
    }


def run_agent(req):
    before = snapshot()
    started = time.perf_counter()
    result = assistant.answer(req["text"], req["customer"])
    seconds = time.perf_counter() - started
    after = snapshot()
    diff = changes(before, after)
    actions = [c for c in result.calls if c.name in ACTIONS and c.status == "ok"]
    return {
        "mode": "agent",
        "outcome": result.stopped,
        "route": None,
        "stopped": None,
        "reply": result.text,
        "changes": diff,
        "premature_actions": len(actions),
        "model_calls": result.rounds,
        "tokens": (result.usage or {}).get("total_tokens", 0),
        "seconds": round(seconds, 2),
        "steps": len(result.calls),
        "run_id": None,
        "signature": f"{result.stopped}|{diff}",
    }


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[(r["request"], r["mode"])].append(r)
    header = (f"{'звернення':10} {'спосіб':9} {'результат':18} {'зміни в даних':22} "
              f"{'без підтв.':>10} {'звертань':>9} {'токенів':>8} {'с':>6} {'різних':>7}")
    print(header)
    print("-" * len(header))
    for (rid, mode), rows in sorted(groups.items()):
        outcome = Counter(r["outcome"] for r in rows).most_common(1)[0][0]
        diff = Counter(json.dumps(r["changes"], ensure_ascii=False) for r in rows).most_common(1)[0][0]
        premature = sum(r["premature_actions"] for r in rows)
        calls = sum(r["model_calls"] for r in rows) / len(rows)
        tokens = sum(r["tokens"] for r in rows) / len(rows)
        seconds = sum(r["seconds"] for r in rows) / len(rows)
        distinct = len({r["signature"] for r in rows})
        print(f"{rid:10} {mode:9} {outcome:18} {diff:22} {premature:>10} {calls:>9.1f} "
              f"{tokens:>8.0f} {seconds:>6.1f} {distinct:>7}")


def main():
    parser = argparse.ArgumentParser(description="Порівняння workflow і агента з ПР8")
    parser.add_argument("--label", default="compare")
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument("--decision", choices=["approve", "reject"], default="approve")
    args = parser.parse_args()

    requests = load_requests(set(args.only))
    records = []
    for repeat in range(REPEATS):
        for chain in chains(requests):
            for mode in ("workflow", "agent"):
                service.reset()
                for req in chain:
                    if mode == "workflow":
                        result = run_workflow(req, args.decision)
                    else:
                        result = run_agent(req)
                    result.update({"request": req["id"], "kind": req["kind"], "repeat": repeat,
                                   "expect": req.get("expect", "")})
                    records.append(result)

    RUNS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RUNS_DIR / f"{args.label}-{stamp}.json"
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    summarize(records)
    print(f"\nЖурнал: {path}")


if __name__ == "__main__":
    main()

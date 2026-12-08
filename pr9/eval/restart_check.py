import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import workflow
from shop import service

STATE = Path(__file__).resolve().parent / "runs" / "restart.json"
TEXT = ("Добрий день! Хочу повернути робот-пилосос із замовлення 10412 — "
        "завеликий для нашої квартири, не підійшов.")


def start_phase():
    service.reset()
    run = workflow.start(TEXT, "C-1003")
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps({"run_id": run.run_id}), encoding="utf-8")
    print(f"створено {run.run_id}: статус {run.status}; заявок у сервісі: {len(service.list_returns('10412'))}")
    print("Зупиніть процес і запустіть: python eval/restart_check.py resume")


def resume_phase():
    run_id = json.loads(STATE.read_text(encoding="utf-8"))["run_id"]
    print(f"після перезапуску звернення {run_id} у черзі: {store_status(run_id)}")
    done = workflow.resume(run_id, True, "перевірка перезапуску")
    print(f"після підтвердження: {done.status}; заявок у сервісі: {len(service.list_returns('10412'))}")
    try:
        workflow.resume(run_id, True, "повторне підтвердження")
    except workflow.RunConflict as exc:
        print(f"повторне підтвердження відхилено: {exc}")
    print(f"після повторного підтвердження заявок: {len(service.list_returns('10412'))}")


def store_status(run_id):
    from app import store
    run = store.load(run_id)
    return run.status if run else "не знайдено"


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "resume":
        resume_phase()
    else:
        start_phase()

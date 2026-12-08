import json
import logging
import os
import re
import tempfile
import threading
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from .state import Run, Step

load_dotenv()
log = logging.getLogger(__name__)

RUNS_DIR = Path(os.getenv("RUNS_DIR", "runs"))
RUN_ID = re.compile(r"^run-[0-9a-f]{10}$")
_lock = threading.RLock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run_path(run_id: str) -> Path:
    return Path(RUNS_DIR) / f"{run_id}.json"


def save(run: Run) -> None:
    run.updated_at = _now()
    directory = Path(RUNS_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(asdict(run), ensure_ascii=False, indent=1, default=str)
    with _lock:
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, _run_path(run.run_id))
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise


def _pick(cls, data: dict) -> dict:
    names = {f.name for f in fields(cls)}
    return {key: value for key, value in data.items() if key in names}


def _from_dict(data: dict) -> Run:
    steps = [Step(**_pick(Step, step)) for step in data.get("steps", [])]
    values = _pick(Run, data)
    values["steps"] = steps
    return Run(**values)


def load(run_id: str) -> Run | None:
    if not RUN_ID.match(run_id or ""):
        return None
    path = _run_path(run_id)
    if not path.exists():
        return None
    return _from_dict(json.loads(path.read_text(encoding="utf-8")))


def list_runs(status: str | None = None) -> list[Run]:
    directory = Path(RUNS_DIR)
    if not directory.exists():
        return []
    runs = []
    for path in directory.glob("run-*.json"):
        try:
            run = _from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            log.warning("звернення %s не читається, пропускаю", path.name)
            continue
        if status is None or run.status == status:
            runs.append(run)
    runs.sort(key=lambda r: r.created_at or "", reverse=True)
    return runs

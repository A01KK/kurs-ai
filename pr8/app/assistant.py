import logging
import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

from . import llm, tools

load_dotenv()

log = logging.getLogger(__name__)

MAX_ROUNDS = max(1, int(os.getenv("TOOL_MAX_ROUNDS", "3")))
MAX_CALLS_PER_ROUND = 5

TEXT_LIMIT = ("Не вдалося завершити відповідь у межах ліміту звернень до моделі. "
              "Спробуйте поставити питання коротше або вкажіть номер замовлення.")
TEXT_EMPTY = "Не вдалося сформулювати відповідь. Спробуйте поставити питання ще раз."
TEXT_INTERNAL = "Сталася внутрішня помилка. Спробуйте пізніше."
TEXT_TOO_MANY = "за одне звертання забагато викликів"


@dataclass
class ToolTrace:
    round: int
    name: str
    arguments: str
    status: str
    reason: str | None = None
    result: dict | list | str | None = None
    elapsed: float | None = None


@dataclass
class Answer:
    text: str
    calls: list[ToolTrace] = field(default_factory=list)
    rounds: int = 0
    stopped: str = "answer"
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


@dataclass
class _Run:
    calls: list[ToolTrace] = field(default_factory=list)
    rounds: int = 0
    model_seconds: float = 0.0
    tool_seconds: float = 0.0
    model: str | None = None
    usage: dict = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    has_usage: bool = False

    def add_reply(self, reply: dict) -> None:
        self.rounds += 1
        self.model_seconds += reply["elapsed"]
        self.model = reply["model"] or self.model
        if reply["usage"]:
            self.has_usage = True
            for key in self.usage:
                self.usage[key] += reply["usage"].get(key) or 0

    def finish(self, text: str, stopped: str) -> Answer:
        return Answer(
            text=text,
            calls=self.calls,
            rounds=self.rounds,
            stopped=stopped,
            model=self.model,
            elapsed={"model": round(self.model_seconds, 3), "tools": round(self.tool_seconds, 4)},
            usage=dict(self.usage) if self.has_usage else None,
        )


def answer(question: str, customer_id: str) -> Answer:
    ctx = tools.Context(customer_id=customer_id)
    run = _Run()
    messages = llm.build_messages(question)
    try:
        return _loop(messages, ctx, run)
    except llm.LLMError as exc:
        return run.finish(exc.message, stopped=exc.code)
    except Exception:
        log.exception("збій циклу помічника")
        return run.finish(TEXT_INTERNAL, stopped="internal")


def _loop(messages: list[dict], ctx: tools.Context, run: _Run) -> Answer:
    specs = tools.specs()
    for round_no in range(1, MAX_ROUNDS + 1):
        final = round_no == MAX_ROUNDS
        reply = llm.chat(messages, specs, tool_choice="none" if final else "auto")
        run.add_reply(reply)

        message = reply["message"]
        messages.append(message)
        text = (message.get("content") or "").strip()
        calls = message.get("tool_calls") or []

        if not calls:
            if not text:
                return run.finish(TEXT_EMPTY, stopped="empty")
            stopped = "length" if reply["finish_reason"] == "length" else "answer"
            return run.finish(text, stopped=stopped)

        if final:
            return run.finish(TEXT_LIMIT, stopped="limit")

        for index, call in enumerate(calls):
            _run_call(call, round_no, index, ctx, messages, run)

    return run.finish(TEXT_LIMIT, stopped="limit")


def _run_call(call: dict, round_no: int, index: int, ctx: tools.Context,
              messages: list[dict], run: _Run) -> None:
    call_id = call.get("id") or f"call_{round_no}_{index}"
    function = call.get("function") or {}
    name = function.get("name") or ""
    raw = function.get("arguments") or ""

    if index >= MAX_CALLS_PER_ROUND:
        outcome = tools.ToolResult("rejected", {"error": "rejected", "message": TEXT_TOO_MANY},
                                   reason=TEXT_TOO_MANY)
        seconds = 0.0
    else:
        started = time.perf_counter()
        outcome = tools.call(name, raw, ctx)
        seconds = time.perf_counter() - started

    run.tool_seconds += seconds
    run.calls.append(ToolTrace(
        round=round_no,
        name=name,
        arguments=raw,
        status=outcome.status,
        reason=outcome.reason,
        result=outcome.content,
        elapsed=round(seconds, 4),
    ))
    messages.append({"role": "tool", "tool_call_id": call_id, "content": tools.render(outcome)})

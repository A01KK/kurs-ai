"""Прогін сценаріїв ПР11 на підставному провайдері — на рівні задач і шлюзу.

    python eval/run_scenarios.py > eval/results.txt

Веб-рівень тут не піднімається (потрібен fastapi); HTTP-сценарії 1, 9, 10, 14
перевіряються через `curl` і `eval/replay.py` на вашій машині. Усе інше — тут:
кожен сценарій читає лише ті рядки журналу, що з'явилися під час нього.
"""

import json
import os
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

BASE = {
    "LLM_PROVIDER": "mock", "LLM_FALLBACK": "none", "LLM_API_KEY": "",
    "MOCK_FIRST_DELAY_MS": "50", "MOCK_DELAY_MS": "5", "MOCK_FAILURE_RATE": "0",
    "MOCK_FAILURE_PLAN": "", "MOCK_FAILURE_KIND": "unavailable", "MOCK_RETRY_AFTER": "1",
    "MOCK_MID_STREAM_AT": "5", "MOCK_CHUNK_WORDS": "3", "MOCK_BILLABLE": "1",
    "LLM_TIMEOUT": "5", "LLM_IDLE_TIMEOUT": "3", "LLM_TOTAL_TIMEOUT": "30",
    "LLM_MAX_ATTEMPTS": "3", "LLM_BACKOFF_BASE": "0.1", "LLM_BACKOFF_MAX": "0.5",
    "LLM_MAX_CONCURRENT": "2", "LLM_SLOT_WAIT": "10",
    "RATE_LIMIT_PER_MINUTE": "1000", "LOG_FILE": "logs/app.jsonl", "LOG_LEVEL": "INFO",
    "CACHE_ENABLED": "1", "CACHE_TTL_SECONDS": "3600", "CACHE_FILE": "state/cache.json",
    "BUDGET_DAILY_USD": "1.00", "BUDGET_WARN_AT": "0.8", "BUDGET_FILE": "state/budget.json",
    "LLM_PRICE_INPUT_PER_1M": "0.30", "LLM_PRICE_OUTPUT_PER_1M": "2.50",
    "LLM_PRICE_CACHED_INPUT_PER_1M": "", "LLM_STREAM_USAGE": "1",
}

RESULTS: list[tuple[str, bool, str]] = []
SECRET = "AIzaTEST-секрет-ключ-123"
LOG = Path("logs/app.jsonl")


def setenv(**kv) -> None:
    for k, v in {**BASE, **{a: str(b) for a, b in kv.items()}}.items():
        os.environ[k] = v


def modules():
    from app import budget, cache, drafting, jobs, samples, telemetry  # noqa
    return budget, cache, drafting, jobs, samples, telemetry


def reset_state() -> None:
    budget, cache, *_ = modules()
    for path in ("state/budget.json", "state/cache.json"):
        Path(path).unlink(missing_ok=True)
    budget._state = None
    cache._entries.clear()
    cache._loaded = False
    for k in cache._stats:
        cache._stats[k] = 0.0 if isinstance(cache._stats[k], float) else 0


def log_offset() -> int:
    return sum(1 for _ in LOG.open(encoding="utf-8")) if LOG.exists() else 0


def new_lines(offset: int) -> list[dict]:
    lines = LOG.read_text(encoding="utf-8").splitlines()[offset:]
    return [json.loads(x) for x in lines if x.strip()]


def run_draft(sample_id: str, client: str = "s", fresh: bool = False, cancel_after: float | None = None,
              request_id: str | None = None):
    _, _, _, jobs, samples, telemetry = modules()
    token = telemetry.request_id_var.set(request_id or f"req-{time.monotonic_ns() % 10**8:08d}")
    t0 = time.monotonic()
    draft = jobs.start(samples.get(sample_id), client, fresh=fresh)
    telemetry.request_id_var.reset(token)
    if cancel_after is not None:
        time.sleep(cancel_after)
        try:
            jobs.cancel(draft.draft_id)
        except jobs.Conflict:
            pass
    while jobs.get(draft.draft_id).status not in jobs.TERMINAL and time.monotonic() - t0 < 60:
        time.sleep(0.01)
    return jobs.get(draft.draft_id), round(time.monotonic() - t0, 3)


def check(name: str, ok: bool, note: str) -> None:
    RESULTS.append((name, ok, note))
    print(f"    [{'PASS' if ok else 'FAIL'}] {note}")


def header(num: str, title: str, settings: str) -> None:
    print(f"\n== {num}. {title}\n   налаштування: {settings}")


def attempts_of(lines: list[dict], draft_id: str) -> list[dict]:
    return [r for r in lines if r.get("event") == "llm.attempt" and r.get("draft_id") == draft_id]


def s01_trace():
    header("1", "траса однієї чернетки за ідентифікатором", "mock, без збоїв")
    setenv()
    off = log_offset()
    reset_state()
    d, _ = run_draft("d01", request_id="req-trace-001")
    lines = new_lines(off)
    mine = [r for r in lines if r.get("draft_id") == d.draft_id]
    events = [r["event"] for r in mine]
    print(f"   записи чернетки {d.draft_id}: {events}")
    check("1", events[:1] == ["draft.created"] and events[-1] == "draft.done",
          "траса починається з draft.created і закінчується draft.done")
    check("1", all(r.get("request_id") == "req-trace-001" for r in mine),
          "усі записи чернетки несуть X-Request-ID запиту, що її створив")


def s03_secrets():
    header("3", "секрети й персональні дані в журналі",
           f"LLM_API_KEY={SECRET[:8]}…, сценарій із текстом клієнта")
    setenv(LLM_API_KEY=SECRET, MOCK_FAILURE_PLAN="unavailable,ok")
    off = log_offset()
    reset_state()
    run_draft("d01")
    run_draft("d02")
    raw = "\n".join(Path(LOG).read_text(encoding="utf-8").splitlines()[off:])
    check("3", SECRET not in raw, "ключ не потрапив у журнал (ані в полях, ані в тексті винятку)")
    names = ["Бондар", "Коваль", "Мельник", "Ірина", "Ірин"]
    leaked = [n for n in names if n in raw]
    check("3", not leaked, f"імен клієнтів у журналі немає{'' if not leaked else ': ' + ', '.join(leaked)}")
    check("3", "10412" not in raw and "R-5001" not in raw,
          "номерів замовлення й заявки з фактів у журналі немає")
    check("3", "робот-пилосос" not in raw and "Сіріус" not in raw,
          "тексту звернень і фактів у журналі немає")
    setenv()


def s02_retry():
    header("2", "чернетка з трьома спробами", "MOCK_FAILURE_PLAN=unavailable,unavailable,ok")
    setenv(MOCK_FAILURE_PLAN="unavailable,unavailable,ok")
    off = log_offset()
    reset_state()
    d, took = run_draft("d03")
    lines = new_lines(off)
    atts = attempts_of(lines, d.draft_id)
    print("   спроби: " + "; ".join(
        f"#{a['attempt']} {a['status']}/{a.get('kind', '-')} {a['level']} cost={a.get('cost'):.6f}"
        f"{'(оц.)' if a.get('cost_estimated') else ''}" for a in atts))
    check("2", len(atts) == 3 and [a["attempt"] for a in atts] == [1, 2, 3],
          "три записи спроб з номерами 1, 2, 3")
    check("2", [a["level"] for a in atts] == ["WARNING", "WARNING", "INFO"],
          "WARNING на невдалих спробах, INFO на успішній")
    retries = [r for r in lines if r.get("event") == "llm.retry" and r.get("draft_id") == d.draft_id]
    check("2", len(retries) == 2, f"два записи llm.retry з паузами {[r['wait_s'] for r in retries]} с")
    check("2", d.status == "done" and d.attempts == 3,
          "підсумок draft.done: attempts=3, статус done")
    total = sum(a["cost"] for a in atts)
    check("2", abs(total - d.cost) < 1e-9,
          f"вартість чернетки = сума трьох спроб (${d.cost:.6f}); збої теж оплачено (вхід)")
    check("2", all(a.get("cost_estimated") for a in atts if a["status"] == "error"),
          "вартість невдалих спроб позначена як оцінка (usage не прийшов)")
    setenv()


def s05_slow():
    header("5", "повільні чернетки", "половина замовлень з MOCK_FIRST_DELAY_MS=1200")
    setenv()
    off = log_offset()
    reset_state()
    for i, sid in enumerate(["d01", "d02", "d03", "d04", "d05", "d06"]):
        setenv(MOCK_FIRST_DELAY_MS=1200 if i % 2 else 50)
        run_draft(sid, client="slow")
    setenv()
    lines = new_lines(off)
    fast = [r["first_token_ms"] for r in lines if r.get("event") == "llm.attempt" and r.get("first_token_ms", 0) < 300]
    slowv = [r["first_token_ms"] for r in lines if r.get("event") == "llm.attempt" and r.get("first_token_ms", 0) >= 300]
    check("5", fast and slowv and min(slowv) > max(fast) * 5,
          f"розподіл видно: до першого фрагмента {min(fast)}–{max(fast)} мс проти {min(slowv)}–{max(slowv)} мс")
    check("5", all((r.get("queue_wait_ms") or 0) < 100 for r in lines if r.get("event") == "llm.attempt"),
          "у цьому сценарії час у черзі мізерний — затримка саме в провайдері (до першого фрагмента)")


def _sequence(seed: int, n: int, ids: list[str], repeat: float) -> list[str]:
    rng = random.Random(seed)
    seq: list[str] = []
    for _ in range(n):
        if seq and rng.random() < repeat:
            seq.append(rng.choice(seq))
        else:
            seq.append(rng.choice(ids))
    return seq


def _stream(seq: list[str], label: str) -> dict:
    off = log_offset()
    t0 = time.monotonic()
    rows = [run_draft(sid, client="replay") for sid in seq]
    wall = round(time.monotonic() - t0, 2)
    lines = new_lines(off)
    calls = sum(1 for r in lines if r.get("event") == "llm.attempt" and r.get("status") == "ok")
    tokens = sum((r.get("tokens_in") or 0) + (r.get("tokens_out") or 0)
                 for r in lines if r.get("event") == "llm.attempt")
    cost = sum(r.get("cost") or 0 for r in lines if r.get("event") == "llm.attempt")
    hits = sum(1 for r in lines if r.get("event") == "cache.hit")
    durs = sorted(d.elapsed.get("total", 0) for d, _ in rows)
    med = durs[len(durs) // 2] if durs else 0
    p95 = durs[min(len(durs) - 1, int(len(durs) * 0.95))] if durs else 0
    print(f"   {label}: звернень {len(seq)}, до провайдера {calls}, токенів {tokens}, "
          f"вартість ${cost:.6f}, влучань {hits}, медіана {med*1000:.0f} мс, p95 {p95*1000:.0f} мс, разом {wall} с")
    return {"orders": len(seq), "provider_calls": calls, "tokens": tokens, "cost": cost,
            "hits": hits, "wall": wall, "median_ms": med * 1000, "p95_ms": p95 * 1000}


def s07_s08_cache_compare():
    header("7–8", "потік замовлень без кешу і з кешем", "--seed 1, 20 замовлень, 50 % повторів")
    ids = ["d01", "d02", "d03", "d04", "d05", "d06", "d07", "d08"]
    seq = _sequence(1, 20, ids, 0.5)
    setenv(CACHE_ENABLED="0")
    reset_state()
    nocache = _stream(seq, "без кешу")
    setenv(CACHE_ENABLED="1")
    reset_state()
    cached = _stream(seq, "з кешем ")
    check("7", nocache["provider_calls"] == len(seq), "без кешу кожне замовлення дійшло до провайдера")
    check("8", cached["provider_calls"] < nocache["provider_calls"] and cached["hits"] > 0,
          f"з кешем звернень {cached['provider_calls']} проти {nocache['provider_calls']}; влучань {cached['hits']}")
    check("8", cached["cost"] < nocache["cost"],
          f"вартість з кешем ${cached['cost']:.6f} проти ${nocache['cost']:.6f}")
    COMPARE.update({"seq": seq, "nocache": nocache, "cached": cached})


COMPARE: dict = {}


def s09_five_same():
    header("9", "пʼять однакових замовлень одночасно з кешем", "чистий кеш, CACHE_ENABLED=1")
    setenv(CACHE_ENABLED="1")
    reset_state()
    off = log_offset()
    _, _, _, jobs, samples, telemetry = modules()
    drafts = [jobs.start(samples.get("d01"), "burst") for _ in range(5)]
    while any(jobs.get(d.draft_id).status not in jobs.TERMINAL for d in drafts):
        time.sleep(0.01)
    lines = new_lines(off)
    calls = sum(1 for r in lines if r.get("event") == "llm.attempt" and r.get("status") == "ok")
    print(f"   до провайдера дійшло {calls} з 5 однакових одночасних замовлень")
    check("9", calls == 5, "промахи всі пʼять: перше ще не записане в кеш (обʼєднання запитів не зроблено)")


def s10_fresh():
    header("10", "«Повторити» обходить кеш", "d01 двічі без fresh, потім з fresh")
    setenv(CACHE_ENABLED="1")
    reset_state()
    a, _ = run_draft("d01")
    b, _ = run_draft("d01")
    c, _ = run_draft("d01", fresh=True)
    print(f"   перша: cached={a.cached}; повтор: cached={b.cached}; fresh: cached={c.cached}, спроб {c.attempts}")
    check("10", (not a.cached) and b.cached and (not c.cached) and c.attempts >= 1,
          "повтор без правок — з кешу; fresh — новий виклик провайдера")


def s11_prompt_version():
    header("11", "нова версія prompt", "змінили PROMPT_VERSION; те саме звернення, що в кеші")
    setenv(CACHE_ENABLED="1")
    reset_state()
    run_draft("d02")
    budget, cache, drafting, *_ = modules()
    old = drafting.PROMPT_VERSION
    drafting.PROMPT_VERSION = "drafts-v2"
    try:
        d, _ = run_draft("d02")
    finally:
        drafting.PROMPT_VERSION = old
    check("11", not d.cached and d.prompt_version == "drafts-v2",
          "промах: старий запис недосяжний; у знімку — нова версія")


def s12_ttl():
    header("12", "термін життя кешу", "CACHE_TTL_SECONDS=1")
    setenv(CACHE_ENABLED="1", CACHE_TTL_SECONDS="1")
    reset_state()
    run_draft("d04")
    time.sleep(1.3)
    d, _ = run_draft("d04")
    check("12", not d.cached, "після TTL — промах")
    setenv(CACHE_TTL_SECONDS="3600")


def s13_budget_warn():
    header("13", "попередження про бюджет", "BUDGET_DAILY_USD=0.0005, BUDGET_WARN_AT=0.8")
    setenv(BUDGET_DAILY_USD="0.0005", CACHE_ENABLED="0")
    reset_state()
    off = log_offset()
    drafts = [run_draft("d05")[0] for _ in range(2)]
    budget, *_ = modules()
    st = budget.status()
    lines = new_lines(off)
    warns = [r for r in lines if r.get("event") == "budget.warn"]
    print(f"   статус: витрачено ${st['spent']:.6f} з ${st['limit']:.4f}, попередження={st['warning']}")
    check("13", st["warning"] and not st["exceeded"], "на 80 % — панель сигналить, ліміт ще не вичерпано")
    check("13", len(warns) == 1 and warns[0]["level"] == "WARNING", "у журналі одне WARNING budget.warn")
    check("13", all(d.status == "done" for d in drafts), "чернетки ще генеруються")


def s14_budget_exhausted():
    header("14", "бюджет вичерпано", "продовження сценарію 13: далі нові чернетки")
    setenv(BUDGET_DAILY_USD="0.0005", CACHE_ENABLED="1")
    off = log_offset()
    run_draft("d05")  # чистий кеш для d05 ще не записаний у цьому прогоні з вимкненим кешем — тому спершу розігріємо
    budget, *_ = modules()
    d_after, _ = run_draft("d06")
    d_cached_hit, _ = run_draft("d05")
    lines = new_lines(off)
    st = budget.status()
    print(f"   статус: витрачено ${st['spent']:.6f} з ${st['limit']:.4f}, вичерпано={st['exceeded']}, відновиться {st['resets_at']}")
    check("14", st["exceeded"], "ліміт вичерпано")
    check("14", d_after.status == "failed" and d_after.error and d_after.error["kind"] == "budget",
          f"нова чернетка: error kind=budget, retryable={d_after.error and d_after.error['retryable']}")
    check("14", d_after.error and d_after.error.get("retry_after", 0) > 0 and d_after.error.get("request_id"),
          "відмова з часом відновлення і request_id; не 500")
    check("14", not any(r.get("event") == "llm.attempt" and r.get("draft_id") == d_after.draft_id for r in lines),
          "до провайдера після відмови не звертались")
    check("14", d_cached_hit.status == "done" and d_cached_hit.cached,
          "влучання в кеш віддається й після вичерпання ліміту")


def s15_restart():
    header("15", "перезапуск процесу", "стан бюджету з диска")
    setenv(BUDGET_DAILY_USD="0.0005")
    budget, *_ = modules()
    budget._state = None  # імітуємо перезапуск: памʼять порожня, диск лишився
    st = budget.status()
    check("15", st["exceeded"], f"після перезапуску ліміт усе ще вичерпано (витрачено ${st['spent']:.6f})")


def s16_two_on_remaining():
    header("16", "два одночасні на залишок бюджету", "залишок ≈ одна чернетка, --orders 2 --concurrency 2")
    budget, cache, drafting, jobs, samples, telemetry = modules()
    setenv(CACHE_ENABLED="0")
    reset_state()
    per = 0.00025
    setenv(BUDGET_DAILY_USD=f"{per * 1.5:.6f}")
    drafts = [jobs.start(samples.get("d07"), "two") for _ in range(2)]
    while any(jobs.get(d.draft_id).status not in jobs.TERMINAL for d in drafts):
        time.sleep(0.01)
    res = [jobs.get(d.draft_id).status for d in drafts]
    st = budget.status()
    print(f"   статуси: {res}; витрачено ${st['spent']:.6f} з ${st['limit']:.6f}")
    check("16", res == ["done", "done"] and st["spent"] > st["limit"],
          "обидві пройшли перевірку до першого запису — перевищення на одне звернення (очікувано, див. висновки)")


def s18_no_usage():
    header("18", "вартість без usage", "MOCK_FAILURE_PLAN=mid_stream (обрив після 5 фрагментів)")
    setenv(MOCK_FAILURE_PLAN="mid_stream", CACHE_ENABLED="0")
    reset_state()
    off = log_offset()
    d, _ = run_draft("d08")
    lines = new_lines(off)
    att = attempts_of(lines, d.draft_id)[0]
    print(f"   обрив: статус {d.status}, partial={d.error and d.error.get('partial')}, "
          f"вартість ${att['cost']:.6f} оцінкою={att['cost_estimated']}, tokens_out={att['tokens_out']}")
    check("18", d.status == "failed" and d.error["partial"], "текст, що встиг прийти, лишився з позначкою збою")
    check("18", att["cost_estimated"] is True and att["cost"] > 0,
          "вартість оцінено за довжиною тексту й позначено як оцінку (usage не прийшов)")
    setenv(MOCK_FAILURE_PLAN="")


def s_cancel_cost():
    header("18б", "скасування посеред генерації: скільки оплачено", "MOCK_DELAY_MS=60, скасування через 0.4 с")
    setenv(MOCK_DELAY_MS="60", CACHE_ENABLED="0")
    reset_state()
    off = log_offset()
    d, _ = run_draft("d02", cancel_after=0.4)
    lines = new_lines(off)
    att = attempts_of(lines, d.draft_id)
    print(f"   статус {d.status}; записи спроб: {[(a['status'], a['cost_estimated']) for a in att]}")
    check("18б", d.status == "cancelled" and att and att[-1]["status"] == "cancelled",
          "скасування зафіксовано як cancelled у журналі спроб")
    check("18б", att and att[-1]["cost"] > 0 and att[-1]["cost_estimated"],
          "токени, витрачені до скасування, зараховано оцінкою")
    setenv(MOCK_DELAY_MS="5")


def s_secret_error_body():
    header("3б", "тіло помилки й заголовок — без секретів", "збій провайдера з ключем у налаштуваннях")
    setenv(LLM_API_KEY=SECRET, MOCK_FAILURE_PLAN="auth")
    reset_state()
    off = log_offset()
    d, _ = run_draft("d01")
    raw = "\n".join(Path(LOG).read_text(encoding="utf-8").splitlines()[off:])
    check("3б", d.error and SECRET not in json.dumps(d.error, ensure_ascii=False),
          "повідомлення для сторінки не містить ключа і технічних подробиць")
    check("3б", SECRET not in raw, "журнал не містить ключа навіть у деталях збою")
    setenv(LLM_API_KEY="", MOCK_FAILURE_PLAN="")


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    Path("state").mkdir(exist_ok=True)
    setenv()
    from app import telemetry
    telemetry.setup()
    for fn in [s01_trace, s02_retry, s03_secrets, s_secret_error_body, s05_slow,
               s07_s08_cache_compare, s09_five_same, s10_fresh, s11_prompt_version, s12_ttl,
               s13_budget_warn, s14_budget_exhausted, s15_restart, s16_two_on_remaining,
               s18_no_usage, s_cancel_cost]:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            RESULTS.append((fn.__name__, False, repr(exc)))
            print(f"    [FAIL] виняток у {fn.__name__}: {exc!r}")
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\nПІДСУМОК: перевірок пройдено {passed} з {len(RESULTS)}")
    print("НЕ ВИКОНАНО тут: сценарії 1 (HTTP X-Request-ID), 4 (через HTTP), 6, 10 (кнопка), 13 (панель), 17 (справжній провайдер).")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())

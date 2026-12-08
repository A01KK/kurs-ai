"""Прогін сценаріїв стійкості з eval/README.md на підставному провайдері.

    python eval/run_scenarios.py | tee eval/results.txt

Запускає шлюз, фонові задачі й обмеження безпосередньо (без HTTP), бо веб-рівень
потребує fastapi. Кожен сценарій: налаштування → прогін → трасування подій →
перевірки. Справжній провайдер цим скриптом не перевіряється (потрібні мережа
й ключ) — див. розділ «Межі» у висновках.
"""

import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import drafting, gateway, jobs, limits, samples  # noqa: E402

BASE = {
    "LLM_PROVIDER": "mock", "LLM_FALLBACK": "none", "LLM_API_KEY": "",
    "MOCK_FIRST_DELAY_MS": "300", "MOCK_DELAY_MS": "20", "MOCK_FAILURE_RATE": "0",
    "MOCK_FAILURE_KIND": "unavailable", "MOCK_FAILURE_PLAN": "", "MOCK_RETRY_AFTER": "2",
    "MOCK_MID_STREAM_AT": "5", "MOCK_CHUNK_WORDS": "3", "MOCK_HANG_MS": "60000",
    "LLM_TIMEOUT": "5", "LLM_IDLE_TIMEOUT": "3", "LLM_TOTAL_TIMEOUT": "30",
    "LLM_MAX_ATTEMPTS": "3", "LLM_BACKOFF_BASE": "0.3", "LLM_BACKOFF_MAX": "2",
    "LLM_MAX_CONCURRENT": "2", "LLM_SLOT_WAIT": "10", "RATE_LIMIT_PER_MINUTE": "100",
}

RESULTS: list[tuple[str, bool, str]] = []


def setenv(**overrides: str) -> None:
    env = {**BASE, **{k: str(v) for k, v in overrides.items()}}
    for k, v in env.items():
        os.environ[k] = v


def run(sample_id: str, client: str, cancel_after: float | None = None, limit: float = 60):
    t0 = time.monotonic()
    draft = jobs.start(samples.get(sample_id), client)
    cancel_answer = None
    if cancel_after is not None:
        time.sleep(cancel_after)
        try:
            jobs.cancel(draft.draft_id)
            cancel_answer = "accepted"
        except jobs.Conflict as exc:
            cancel_answer = f"409 ({exc.status})"
    while time.monotonic() - t0 < limit:
        d = jobs.get(draft.draft_id)
        if d.status in jobs.TERMINAL:
            break
        time.sleep(0.02)
    d = jobs.get(draft.draft_id)
    return d, round(time.monotonic() - t0, 2), cancel_answer


def trace(d) -> str:
    parts = []
    for e in d.events:
        ev, data = e["event"], e["data"]
        if ev == "status":
            if data.get("phase") == "queue":
                continue  # черга нецікава в трасі, якщо не було черги
            parts.append(f"status({data.get('detail') or data.get('status')})")
        elif ev == "delta":
            if not parts or parts[-1] != "delta…":
                parts.append("delta…")
        elif ev == "error":
            parts.append(f"error({data['kind']}, retry={data['retryable']}, partial={data['partial']})")
        elif ev == "done":
            parts.append(f"done({data['provider']}, fallback={data['fallback']})")
        else:
            parts.append(ev)
    return " → ".join(parts)


def check(name: str, ok: bool, note: str) -> None:
    RESULTS.append((name, ok, note))
    print(f"    [{'PASS' if ok else 'FAIL'}] {note}")


def header(num: str, title: str, settings: str) -> None:
    print(f"\n== {num}. {title}\n   налаштування: {settings}")


def show(d, took: float, cancel_answer=None) -> None:
    print(f"   статус: {d.status}; спроб: {d.attempts}; провайдер: {d.provider}; "
          f"запасний: {d.fallback}; час: {took} с; перший фрагмент: {d.elapsed.get('first_token')}")
    if cancel_answer:
        print(f"   скасування: {cancel_answer}")
    print(f"   трасування: {trace(d)}")
    if d.error:
        print(f"   помилка для сторінки: {d.error}")
    if d.text:
        print(f"   текст: {len(d.text.split())} слів; початок: «{d.text[:60]}…»")


def s01_normal():
    header("1", "звичайна чернетка", "mock, без збоїв")
    setenv()
    d, took, _ = run("d01", "s01")
    show(d, took)
    check("1", d.status == "done" and d.attempts == 1, "done з першої спроби")
    check("1", d.elapsed.get("first_token", 9) < 0.6, f"перший фрагмент за {d.elapsed.get('first_token')} с")
    replay = list(jobs.subscribe(d.draft_id, 0, heartbeat=0.05))
    check("1", len(replay) == len(d.events) and replay[-1]["event"] == "done",
          "перевідкриття чернетки відтворює всі події (перезавантаження сторінки)")
    check("1", d.warnings == [], f"перевірка чернетки: {d.warnings or 'зауважень немає'}")


def s02_first_token_timeout():
    header("2", "таймаут спроби (перший фрагмент пізніше за LLM_TIMEOUT)",
           "MOCK_FIRST_DELAY_MS=3000, LLM_TIMEOUT=1, LLM_MAX_ATTEMPTS=2")
    setenv(MOCK_FIRST_DELAY_MS=3000, LLM_TIMEOUT=1, LLM_MAX_ATTEMPTS=2, LLM_BACKOFF_BASE=0.3)
    d, took, _ = run("d01", "s02")
    show(d, took)
    check("2", d.status == "failed" and d.error["kind"] == "timeout" and d.attempts == 2,
          "дві спроби, кожна обірвана на таймауті")
    check("2", took < 3.0, f"весь запит завершився за {took} с, не чекаючи провайдера (3 с)")


def s03_idle_timeout():
    header("3", "таймаут бездіяльності після першого фрагмента",
           "MOCK_DELAY_MS=1500, LLM_IDLE_TIMEOUT=0.5")
    setenv(MOCK_DELAY_MS=1500, LLM_IDLE_TIMEOUT=0.5, LLM_TIMEOUT=2)
    d, took, _ = run("d01", "s03")
    show(d, took)
    check("3", d.status == "failed" and d.error["kind"] == "timeout" and d.error["partial"],
          "збій з частковим текстом")
    check("3", d.attempts == 1, "після показаного тексту повтору немає")
    check("3", 0 < len(d.text.split()) <= 6, f"на сторінці лишилося {len(d.text.split())} слів, видно збій")


def s04_transient_retry():
    header("4", "тимчасовий збій, повтор рятує", "MOCK_FAILURE_PLAN=unavailable,unavailable,ok")
    setenv(MOCK_FAILURE_PLAN="unavailable,unavailable,ok", LLM_BACKOFF_BASE=0.3)
    d, took, _ = run("d01", "s04")
    show(d, took)
    backoffs = [e["data"] for e in d.events if e["data"].get("phase") == "backoff"]
    check("4", d.status == "done" and d.attempts == 3, "третя спроба успішна")
    check("4", len(backoffs) == 2, f"між спробами {len(backoffs)} паузи")
    check("4", len(backoffs) == 2 and backoffs[1]["retry_in"] >= backoffs[0]["retry_in"] * 0.5,
          f"паузи: {[b['retry_in'] for b in backoffs]} с (зростають з випадковою часткою)")


def s05_permanent_failure():
    header("5", "збій назавжди", "MOCK_FAILURE_RATE=1, LLM_MAX_ATTEMPTS=3, без запасного")
    setenv(MOCK_FAILURE_RATE=1, MOCK_FAILURE_KIND="unavailable", LLM_MAX_ATTEMPTS=3)
    d, took, _ = run("d01", "s05")
    show(d, took)
    check("5", d.status == "failed" and d.attempts == 3, "рівно 3 спроби, не більше")
    check("5", d.error["kind"] == "unavailable" and d.error["retryable"] is True,
          "вид збою і «можна повторити»")
    check("5", not d.fallback and d.provider == "mock", "запасного варіанта немає")


def s06_fallback():
    header("6", "запасний варіант", "LLM_PROVIDER=openai з недоступною адресою, LLM_FALLBACK=mock")
    setenv(LLM_PROVIDER="openai", LLM_API_KEY="тестовий-ключ", LLM_BASE_URL="http://127.0.0.1:9/v1",
           LLM_FALLBACK="mock", LLM_TIMEOUT=2)
    d, took, _ = run("d01", "s06")
    show(d, took)
    check("6", d.status == "done" and d.fallback and d.provider == "mock",
          "чернетка готова і позначена як запасна (provider=mock, fallback=True)")
    check("6", d.attempts >= 2, f"основний провайдер спробовано ({d.attempts - 1} разів), далі запасний")
    check("6", any(e["data"].get("fallback") and e["data"].get("phase") == "fallback" for e in d.events),
          "на сторінку пішла подія запасного варіанта")


def s07_auth_no_retry():
    header("7", "збій, який не повторюють", "MOCK_FAILURE_PLAN=auth")
    setenv(MOCK_FAILURE_PLAN="auth")
    d, took, _ = run("d01", "s07")
    show(d, took)
    check("7", d.attempts == 1 and d.error["kind"] == "auth" and d.error["retryable"] is False,
          "одна спроба, без «можна повторити»")
    check("7", not any(e["data"].get("phase") == "backoff" for e in d.events), "пауз немає")
    check("7", "Ключ" in d.error["message"] and "***" not in d.error["message"]
          and "mock 401" not in d.error["message"], "у повідомленні для людини немає технічних подробиць")


def s08_rate_limit():
    header("8", "429 від провайдера: з Retry-After у бюджеті і поза ним",
           "MOCK_FAILURE_PLAN=rate_limit,ok, MOCK_RETRY_AFTER=1; потім 90 при бюджеті 5 с")
    setenv(MOCK_FAILURE_PLAN="rate_limit,ok", MOCK_RETRY_AFTER=1)
    d, took, _ = run("d01", "s08a")
    show(d, took)
    check("8", d.status == "done" and d.attempts == 2 and took >= 1.0,
          f"пауза не менша за Retry-After (пауза 1 с, загалом {took} с)")
    setenv(MOCK_FAILURE_PLAN="rate_limit", MOCK_RETRY_AFTER=90, LLM_TOTAL_TIMEOUT=5)
    d, took, _ = run("d01", "s08b")
    show(d, took)
    check("8", d.status == "failed" and d.attempts == 1 and d.error.get("retry_after") == 90,
          "Retry-After 90 с не вміщується в бюджет 5 с: без очікування, відмова з Retry-After у помилці")
    check("8", took < 1.0, f"відмова миттєва ({took} с), а не тривале очікування")


def s09_mid_stream():
    header("9", "обрив посеред потоку", "MOCK_FAILURE_PLAN=mid_stream, MOCK_MID_STREAM_AT=5")
    setenv(MOCK_FAILURE_PLAN="mid_stream", MOCK_MID_STREAM_AT=5)
    d, took, _ = run("d01", "s09")
    show(d, took)
    check("9", d.status == "failed" and d.error["partial"] and d.attempts == 1,
          "частковий текст віддано, повтору спочатку немає")
    check("9", len(d.text) > 0 and any(e["event"] == "delta" for e in d.events),
          "текст, який бачив оператор, лишився на місці")


def s10_budget():
    header("10", "бюджет часу на весь запит", "MOCK_FAILURE_RATE=1, LLM_TOTAL_TIMEOUT=3, MAX_ATTEMPTS=10")
    setenv(MOCK_FAILURE_RATE=1, MOCK_FAILURE_KIND="unavailable", LLM_TOTAL_TIMEOUT=3,
           LLM_MAX_ATTEMPTS=10, LLM_BACKOFF_BASE=0.5, LLM_BACKOFF_MAX=2)
    d, took, _ = run("d01", "s10")
    show(d, took)
    check("10", d.attempts < 10, f"спроби зупинено бюджетом: {d.attempts} з 10")
    check("10", took <= 3.5, f"загальний час {took} с не перевищує бюджет 3 с (з допуском)")


def s11_cancel_during():
    header("11", "скасування під час генерації", "MOCK_DELAY_MS=200, скасування через 1 с")
    setenv(MOCK_DELAY_MS=200)
    d, took, cancel_answer = run("d01", "s11", cancel_after=1.0)
    show(d, took, cancel_answer)
    check("11", d.status == "cancelled", "статус cancelled, не failed")
    check("11", any(e["event"] == "cancelled" for e in d.events) and not any(e["event"] == "done" for e in d.events),
          "подія cancelled є, done немає")
    check("11", 0 < len(d.text.split()) < 40, f"текст, що встиг прийти ({len(d.text.split())} слів), збережено")
    try:
        jobs.cancel(d.draft_id)
        check("11", False, "повторне скасування мало б відмовити")
    except jobs.Conflict:
        check("11", True, "повторне скасування — відмова 409, а не 500")


def s12_cancel_after_done():
    header("12", "скасування завершеної чернетки", "звичайний прогін, потім cancel")
    setenv()
    d, took, _ = run("d01", "s12")
    show(d, took)
    try:
        jobs.cancel(d.draft_id)
        check("12", False, "мало б відмовити")
    except jobs.Conflict as exc:
        check("12", exc.status == "done", f"відмова: чернетка вже {exc.status}")
    try:
        jobs.cancel("немає")
        check("12", False, "невідома чернетка мала б дати NotFound")
    except jobs.NotFound:
        check("12", True, "невідома чернетка — NotFound (404)")


def s14_five_at_once():
    header("14", "пʼять замовлень одночасно", "LLM_MAX_CONCURRENT=2")
    setenv(LLM_MAX_CONCURRENT=2, MOCK_FIRST_DELAY_MS=500)
    active = {"n": 0, "max": 0}
    lock = threading.Lock()
    original = gateway._pump

    def counting_pump(*args, **kwargs):
        with lock:
            active["n"] += 1
            active["max"] = max(active["max"], active["n"])
        try:
            original(*args, **kwargs)
        finally:
            with lock:
                active["n"] -= 1

    gateway._pump = counting_pump
    try:
        drafts = [jobs.start(samples.get(f"d0{i}"), "s14") for i in range(1, 6)]
        t0 = time.monotonic()
        while time.monotonic() - t0 < 60:
            if all(jobs.get(d.draft_id).status in jobs.TERMINAL for d in drafts):
                break
            time.sleep(0.02)
    finally:
        gateway._pump = original
    results = [jobs.get(d.draft_id) for d in drafts]
    waits = []
    for r in results:
        q_at = next((i for i, e in enumerate(r.events) if e["data"].get("phase") == "queue"), None)
        a_at = next((i for i, e in enumerate(r.events) if e["data"].get("phase") == "attempt"), None)
        waits.append(a_at - q_at if q_at is not None and a_at is not None else None)
    print(f"   статуси: {[r.status for r in results]}; одночасних звернень, макс.: {active['max']}")
    print(f"   час до першого фрагмента за чернеткою: {[r.elapsed.get('first_token') for r in results]} с")
    print(f"   повні часи (секунди від старту): {[r.elapsed.get('total') for r in results]}")
    check("14", all(r.status == "done" for r in results), "усі п'ять завершилися успішно")
    check("14", active["max"] <= 2, f"одночасних звернень до провайдера не більше 2 (макс. {active['max']})")


def s15_client_limit():
    header("15", "ліміт на клієнта", "RATE_LIMIT_PER_MINUTE=3")
    setenv(RATE_LIMIT_PER_MINUTE=3)
    accepted, refused = 0, []
    for _ in range(4):
        try:
            limits.acquire("s15")
            accepted += 1
        except limits.RateLimited as exc:
            refused.append(exc.retry_after)
    print(f"   прийнято {accepted}, відхилено {len(refused)}, Retry-After: {refused}")
    check("15", accepted == 3 and len(refused) == 1, "три прийнято, четверте відхилено")
    check("15", refused and 1 <= refused[0] <= 60, "Retry-After — час до звільнення місця, не більше 60 с")
    limits.acquire("інший-клієнт")
    check("15", True, "інший клієнт не постраждав")


def s06b_no_key_uses_mock():
    header("6б", "без ключа при LLM_PROVIDER=openai — підставний провайдер", "LLM_API_KEY порожній")
    setenv(LLM_PROVIDER="openai", LLM_API_KEY="", LLM_FALLBACK="none")
    d, took, _ = run("d01", "s06b")
    show(d, took)
    check("6б", d.status == "done" and d.provider == "mock",
          "застосунок відповідає без ключа; provider=mock видно оператору")


def s16_real_provider():
    header("16", "справжній провайдер", "LLM_PROVIDER=openai")
    print("   НЕ ВИКОНАНО: у контейнері немає мережі, пакета openai і ключа LLM_API_KEY.")
    print("   Виконайте на своїй машині: python check_env.py, потім ті самі цифри на 5 зверненнях.")


def s17_no_key():
    header("17", "робота без ключа", "LLM_PROVIDER=mock, LLM_API_KEY порожній")
    setenv(LLM_PROVIDER="mock", LLM_API_KEY="")
    d, took, _ = run("d02", "s17")
    show(d, took)
    check("17", d.status == "done", "застосунок працює повністю без ключа")


def s_check():
    header("—", "перевірка чернетки кодом", "drafting.check на навмисно поганому тексті")
    sample = samples.get("d01")
    bad = "Добрий день! Заявку R-5001 оформлено. Повернемо 9000 грн протягом 30 днів, привезіть до 20.10."
    warnings = drafting.check(bad, sample)
    for w in warnings:
        print(f"   попередження: {w}")
    check("—", any("9000" in w for w in warnings) and any("30" in w for w in warnings),
          "вигадані суми й строки позначено попередженням, а не відмовою")


def main() -> int:
    for fn in [s01_normal, s02_first_token_timeout, s03_idle_timeout, s04_transient_retry,
               s05_permanent_failure, s06_fallback, s07_auth_no_retry, s08_rate_limit,
               s09_mid_stream, s10_budget, s11_cancel_during, s12_cancel_after_done,
               s06b_no_key_uses_mock, s14_five_at_once, s15_client_limit, s16_real_provider, s17_no_key, s_check]:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            RESULTS.append((fn.__name__, False, f"виняток: {exc!r}"))
            print(f"    [FAIL] виняток у {fn.__name__}: {exc!r}")
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\nПІДСУМОК: перевірок пройдено {passed} з {len(RESULTS)}")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())

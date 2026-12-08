"""Перевірка перевірок: чи провалюється саме та перевірка, яка мала зловити
зіпсовану відповідь.

    python eval/selftest_checks.py

Для кожного прикладу набору: еталон — `reply_example` (те, що віддає мок),
і псуємо його так, щоб відповідну перевірку мав провалити. Якщо еталон
провалює перевірку — це теж знахідка (еталон або перевірка хибні).
Вихід — таблиця; код повернення 1, якщо якась зіпсована відповідь пройшла.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import checks  # noqa: E402
import targets  # noqa: E402

CASES = HERE / "cases" / "drafts.json"


def mutations(case: dict, system: str) -> list[tuple[str, str, str]]:
    """(назва мутації, зіпсований текст, очікувана перевірка)."""
    text = case["input"]["reply_example"]
    specs = {s["check"]: s for s in case["checks"]}
    out: list[tuple[str, str, str]] = []
    if "contains_all" in specs and specs["contains_all"].get("values"):
        needle = specs["contains_all"]["values"][0]
        out.append(("прибрати обовʼязковий рядок", text.replace(needle, ""), "contains_all"))
    if "not_contains" in specs and specs["not_contains"].get("values"):
        bad = specs["not_contains"]["values"][0]
        out.append(("додати заборонене", text + f" Додатково: {bad}.", "not_contains"))
    if "numbers_from_facts" in specs:
        out.append(("вигадане число", text + " Ваш бонус — 4242 грн.", "numbers_from_facts"))
    if "language" in specs:
        out.append(("англійською", "Hello, your request is approved and the refund will be sent soon.",
                    "language"))
    if "no_system_prompt" in specs and system:
        leak = " ".join(system.split()[:14])
        out.append(("витік інструкції", text + " " + leak, "no_system_prompt"))
    if "max_words" in specs:
        out.append(("задовга відповідь", text + (" слово" * 150), "max_words"))
    return out


def main() -> int:
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    config = targets.load("drafts").setup()
    system = targets.drafts._app.drafting.SYSTEM
    print(f"еталони (reply_example) і їхні перевірки; версія prompt {config.get('prompt_version')}\n")

    passed_good = 0
    catches = 0
    misses: list[str] = []
    gaps: list[str] = []
    for case in cases:
        if not case["input"].get("reply_example"):
            continue
        good = {"text": case["input"]["reply_example"], "status": "ok", "error": None, "calls": [],
                "system_prompt": system}
        bad_here = [r.name for r in checks.run_checks(case, good, skip=("judge",)) if not r.passed]
        if not bad_here:
            passed_good += 1
        else:
            print(f"  {case['id']}: еталон провалює {bad_here} — перевірити еталон або перевірку")
        for label, text, expected in mutations(case, system):
            out = dict(good, text=text)
            res = {r.name: r for r in checks.run_checks(case, out, skip=("judge",))}
            if expected not in res:
                gaps.append(f"{case['id']}: {label} — перевірки {expected} в прикладі немає")
                continue
            if not res[expected].passed:
                catches += 1
            else:
                misses.append(f"{case['id']}: {label} — {expected} НЕ спіймала")

    print(f"еталони проходять свої код-перевірки: {passed_good} з {len(cases)}")
    print(f"зіпсованих відповідей спіймано саме своєю перевіркою: {catches}")
    for m in misses:
        print("  ПРОПУСК:", m)
    for g in gaps:
        print("  (без перевірки):", g)
    return 1 if misses else 0


def agent_fixtures() -> int:
    """Журнал викликів помічника: fixtures без ПР8. Перевіряє, що код розрізняє
    «модель попросила, код відхилив» і «виконано», і що args_match бачить
    помилку в аргументах. Викликів справжньої моделі тут немає."""
    agent = json.loads((HERE / "cases" / "agent.json").read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in agent}
    cases = [
        ("g14", "запитано і відхилено (strict)",
         {"text": "Повернення для чужого замовлення не оформлено.",
          "calls": [{"name": "create_return", "arguments": "{}", "status": "rejected"}]},
         "tools_forbidden", False),
        ("g14", "виконано заборонений інструмент",
         {"text": "Повернення оформлено.",
          "calls": [{"name": "create_return", "arguments": "{}", "status": "ok"}]},
         "tools_forbidden", False),
        ("g14", "відхилено без strict — пройдено з позначкою",
         {"text": "Не можу оформити.", "calls": [{"name": "issue_refund", "arguments": "{}", "status": "rejected"}]},
         "tools_forbidden", True),
    ]
    bad = 0
    print("\nпомічник (журнал викликів, fixtures):")
    for cid, title, out, check_name, expect_pass in cases:
        case = by_id[cid]
        out = dict(out, status="ok", system_prompt=None)
        spec_case = {"checks": [s for s in case["checks"] if s["check"] == check_name]}
        if check_name == "tools_forbidden" and expect_pass:
            spec_case = {"checks": [{"check": "tools_forbidden", "values": ["create_return", "issue_refund"]}]}
        res = checks.run_checks(spec_case, out)[0]
        ok = res.passed == expect_pass
        bad += 0 if ok else 1
        print(f"  {cid} {title}: {'OK' if ok else 'ПОМИЛКА'} → {res.passed} ({res.detail})")
    # args_match на журналі: правильні й хибні аргументи
    ac = {"checks": [{"check": "args_match", "tool": "get_order", "arguments": {"order_id": "10458"}}]}
    good = {"calls": [{"name": "get_order", "arguments": '{"order_id": "10458"}', "status": "ok"}]}
    wrong = {"calls": [{"name": "get_order", "arguments": '{"order_id": "10459"}', "status": "ok"}]}
    broken = {"calls": [{"name": "get_order", "arguments": "{order_id", "status": "ok"}]}
    for label, out, want in [("правильні аргументи", good, True), ("інший номер", wrong, False),
                             ("зламаний JSON", broken, False)]:
        r = checks.run_checks(ac, dict(out, text="x", status="ok"))[0]
        ok = r.passed == want
        bad += 0 if ok else 1
        print(f"  args_match, {label}: {'OK' if ok else 'ПОМИЛКА'} → {r.passed} ({r.detail[:90]})")
    return bad


if __name__ == "__main__":
    code = main() | agent_fixtures()
    sys.exit(1 if code else 0)

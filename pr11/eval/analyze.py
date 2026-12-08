"""Аналіз журналу: повільні, невдалі й повторні виклики, витрати, кеш.

Запуск із папки pr11:

    python eval/analyze.py                       # logs/app.jsonl, усі розділи
    python eval/analyze.py logs/app.jsonl --since 2026-10-23 --section slow

Читання файлу, відбір за датою і допоміжні функції готові. Розділи
звіту — заготовки: поля, за якими вони працюють, — ваші, бо назви
подій і полів ви обрали, коли писали записи в шлюзі й фонових задачах.
`summary` працює на будь-якому журналі й показує, що в ньому взагалі є.

Орієнтир для кожного розділу — питання, на яке він відповідає; воно в
докстрінгу. Відповідь — числа й кілька рядків журналу, а не переказ.
"""

import argparse
import datetime
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(path: Path, since: str | None = None) -> list[dict]:
    """Прочитати JSON lines. Рядки, які не розбираються, рахуються й
    пропускаються; `since` — дата або час у форматі ISO, від якого брати
    записи (порівнюється з полем `ts` як рядок)."""
    records: list[dict] = []
    broken = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                broken += 1
                continue
            if since and str(record.get("ts", "")) < since:
                continue
            records.append(record)
    if broken:
        print(f"(пропущено рядків, що не розбираються: {broken})", file=sys.stderr)
    return records


def percentile(values: list[float], p: float) -> float | None:
    """p-й процентиль (0 ≤ p ≤ 1) за найближчим рангом; `None` для
    порожнього списку."""
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[index]


def group(records: list[dict], key: str) -> dict:
    """Згрупувати записи за значенням поля."""
    groups: dict = defaultdict(list)
    for record in records:
        groups[record.get(key)].append(record)
    return groups


def summary(records: list[dict]) -> None:
    """Що взагалі є в журналі: скільки записів, за який час, яких подій і
    рівнів скільки. Працює на будь-якому журналі."""
    if not records:
        print("записів немає")
        return
    stamps = [r.get("ts", "") for r in records]
    print(f"записів: {len(records)}; від {min(stamps)} до {max(stamps)}")
    print("рівні:", dict(Counter(r.get("level") for r in records)))
    print("події:")
    for event, count in Counter(r.get("event") for r in records).most_common():
        print(f"  {count:>6}  {event}")


def _by_event(records: list[dict], *events: str) -> list[dict]:
    return [r for r in records if r.get("event") in events]


def _ms(values: list[float]) -> str:
    if not values:
        return "немає даних"
    med = percentile(values, 0.5)
    p95 = percentile(values, 0.95)
    return f"медіана {med:.0f} мс, p95 {p95:.0f} мс, максимум {max(values):.0f} мс (n={len(values)})"


def _attempts_by_draft(records: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in _by_event(records, "llm.attempt"):
        if r.get("draft_id"):
            out[r["draft_id"]].append(r)
    return out


def _client_of(records: list[dict]) -> dict[str, str]:
    return {r["draft_id"]: r.get("client", "?") for r in _by_event(records, "draft.created")
            if r.get("draft_id")}


def slow(records: list[dict]) -> None:
    """Які виклики найповільніші й що таке «повільно» в цих числах?

    Розподіл тривалості звертань до провайдера (медіана, p95, максимум),
    а не середнє; десятка найдовших із ідентифікаторами, провайдером,
    моделлю, спробою; де пройшов час — у черзі, до першого фрагмента чи
    в генерації; розріз за провайдером і годиною.
    """
    done = [r for r in _by_event(records, "draft.done") if not r.get("cached")]
    attempts = [r for r in _by_event(records, "llm.attempt") if r.get("status") == "ok"]
    print(f"чернетки (від початку до кінця): {_ms([r['total_ms'] for r in done if 'total_ms' in r])}")
    print(f"звернення до провайдера (успішні): {_ms([r['duration_ms'] for r in attempts if 'duration_ms' in r])}")

    queue_ms = [r["queue_wait_ms"] for r in attempts if "queue_wait_ms" in r]
    first_ms = [r["first_token_ms"] for r in attempts if isinstance(r.get("first_token_ms"), (int, float))]
    print(f"у черзі одночасності: {_ms(queue_ms)}")
    print(f"до першого фрагмента: {_ms(first_ms)}")

    by_draft = _attempts_by_draft(records)
    print("\nнайповільніші чернетки (звідки взявся час):")
    rows = sorted(done, key=lambda r: r.get("total_ms", 0), reverse=True)[:10]
    if not rows:
        print("  немає завершених чернеток")
    for r in rows:
        ok = [a for a in by_draft.get(r.get("draft_id"), []) if a.get("status") == "ok"]
        a = ok[-1] if ok else {}
        gen = (a.get("duration_ms") or 0) - (a.get("first_token_ms") or 0)
        print(f"  {r.get('draft_id')}  разом {r.get('total_ms', 0):>6} мс  "
              f"черга {a.get('queue_wait_ms', '?')} мс  до 1-го фрагмента {a.get('first_token_ms', '?')} мс  "
              f"генерація {max(gen, 0)} мс  {r.get('provider')}/{r.get('model')}  спроб {r.get('attempts')}")

    print("\nрозріз за провайдером:")
    for prov, items in group(attempts, "provider").items():
        print(f"  {prov}: {_ms([g['duration_ms'] for g in items if 'duration_ms' in g])}")

    print("\nрозріз за годиною (UTC, медіана мс):")
    hours: dict[str, list[float]] = defaultdict(list)
    for a in attempts:
        if "duration_ms" in a and a.get("ts"):
            hours[str(a["ts"])[:13]].append(a["duration_ms"])
    for hour in sorted(hours):
        print(f"  {hour}:00  {percentile(hours[hour], 0.5):.0f} мс  (n={len(hours[hour])})")


def failed(records: list[dict]) -> None:
    """Що й чому не вдалося?

    Невдалі спроби за видом збою; остаточні збої чернеток; частка
    чернеток із невдалою першою спробою, які все ж завершилися успіхом
    (чи окупилися повтори); вартість спроб, які нічого не дали.
    """
    errs = [r for r in _by_event(records, "llm.attempt") if r.get("status") == "error"]
    print(f"невдалих спроб: {len(errs)}")
    for kind, n in Counter(r.get("kind") for r in errs).most_common():
        print(f"  {n:>5}  {kind}")
    wasted = sum(r.get("cost") or 0 for r in errs)
    est = sum(1 for r in errs if r.get("cost_estimated"))
    print(f"вартість невдалих спроб: ${wasted:.6f} (оцінок: {est} з {len(errs)})")

    finals = _by_event(records, "draft.failed")
    print(f"\nостаточних збоїв чернеток: {len(finals)}")
    for kind, n in Counter(r.get("kind") for r in finals).most_common():
        print(f"  {n:>5}  {kind}")

    by_draft = _attempts_by_draft(records)
    first_failed = [d for d, atts in by_draft.items()
                    if any(a.get("attempt") == 1 and a.get("status") != "ok" for a in atts)]
    rescued = [d for d in first_failed
               if any(r.get("draft_id") == d for r in _by_event(records, "draft.done"))]
    if first_failed:
        share = len(rescued) / len(first_failed) * 100
        print(f"\nчернеток з невдалою першою спробою: {len(first_failed)}; "
              f"з них завершилися успіхом: {len(rescued)} ({share:.0f} %)")
    else:
        print("\nчернеток з невдалою першою спробою немає")


def repeated(records: list[dict]) -> None:
    """Що ми робили двічі?

    Той самий ключ кешу кілька разів за короткий час (кандидати на кеш
    і питання «чому»); чернетки з кількома спробами (повтори шлюзу);
    клієнти з серіями замовлень за хвилину.
    """
    keys = Counter(r.get("cache_key") for r in _by_event(records, "cache.miss", "cache.hit", "cache.bypass")
                   if r.get("cache_key"))
    dup = [(k, n) for k, n in keys.most_common() if n > 1]
    print(f"ключів кешу, що повторювалися: {len(dup)}")
    for k, n in dup[:10]:
        print(f"  {k}  звернень {n}")

    by_draft = _attempts_by_draft(records)
    multi = {d: len(a) for d, a in by_draft.items() if len(a) > 1}
    print(f"\nчернеток з кількома спробами (повтори шлюзу): {len(multi)}")

    clients = _client_of(records)
    stamps: dict[str, list[datetime.datetime]] = defaultdict(list)
    for r in _by_event(records, "draft.created"):
        try:
            stamps[r.get("client", "?")].append(datetime.datetime.fromisoformat(str(r["ts"])))
        except (KeyError, ValueError):
            pass
    bursts = []
    for client, times in stamps.items():
        times.sort()
        best = max((sum(1 for t in times[i:] if (t - times[i]).total_seconds() <= 60)
                    for i in range(len(times))), default=0)
        bursts.append((best, client))
    print("\nклієнти: найбільше замовлень за будь-яку хвилину:")
    for best, client in sorted(bursts, reverse=True)[:5]:
        print(f"  {client}: {best}")
    _ = clients  # зарезервовано для розрізу повторів за клієнтом


def spend(records: list[dict]) -> None:
    """Скільки це коштувало?

    Вартість і токени за день, за модель, за клієнта; середня вартість
    чернетки; частка вартості, яка припала на спроби зі збоєм і на
    запасний варіант; скільки записів без вартості або з оцінкою.
    """
    attempts = [r for r in _by_event(records, "llm.attempt") if r.get("cost") is not None]
    if not attempts:
        print("вартості в журналі немає")
        return
    clients = _client_of(records)
    total = sum(a["cost"] for a in attempts)
    estimated = sum(1 for a in attempts if a.get("cost_estimated"))
    print(f"усього: ${total:.6f} за {len(attempts)} звернень; оцінок (без usage): {estimated}")

    print("\nза днем (UTC):")
    per_day: dict[str, float] = defaultdict(float)
    for a in attempts:
        per_day[str(a.get("ts", ""))[:10]] += a["cost"]
    for day in sorted(per_day):
        print(f"  {day}  ${per_day[day]:.6f}")

    print("\nза моделлю (токени вхід/вихід):")
    for model, items in group(attempts, "model").items():
        tin = sum(g.get("tokens_in") or 0 for g in items)
        tout = sum(g.get("tokens_out") or 0 for g in items)
        print(f"  {model}: ${sum(g['cost'] for g in items):.6f}  токенів {tin}/{tout}")

    print("\nза клієнтом:")
    per_client: dict[str, float] = defaultdict(float)
    for a in attempts:
        per_client[clients.get(a.get("draft_id"), "?")] += a["cost"]
    for client, c in sorted(per_client.items(), key=lambda kv: -kv[1]):
        print(f"  {client}: ${c:.6f}")

    done = [r for r in _by_event(records, "draft.done") if not r.get("cached")]
    if done:
        print(f"\nсередня вартість чернетки: ${sum(r.get('cost') or 0 for r in done) / len(done):.6f}")
    wasted = sum(a["cost"] for a in attempts if a.get("status") != "ok")
    fb = sum(a["cost"] for a in attempts if a.get("fallback"))
    if total:
        print(f"частка спроб зі збоєм: {wasted / total * 100:.1f} %; частка запасного варіанта: {fb / total * 100:.1f} %")


def cache_report(records: list[dict]) -> None:
    """Що дав кеш?

    Влучання, промахи, обходи (`fresh`) і частка влучань; скільки
    звертань до провайдера й грошей заощаджено; які звернення
    повторювалися найчастіше.
    """
    hits = _by_event(records, "cache.hit")
    misses = _by_event(records, "cache.miss")
    bypass = _by_event(records, "cache.bypass")
    total = len(hits) + len(misses)
    print(f"влучань: {len(hits)}; промахів: {len(misses)}; обійдено (fresh): {len(bypass)}")
    if total:
        print(f"частка влучань серед звернень без fresh: {len(hits) / total * 100:.1f} %")
    saved = sum(h.get("saved_cost") or 0 for h in hits)
    print(f"заощаджено грошей (за вартістю, яку коштувало б звертання): ${saved:.6f}")
    print(f"звернень до провайдера, яких уникли: {len(hits)}")

    charged = [r for r in _by_event(records, "llm.attempt") if r.get("status") == "ok"]
    print(f"звернень до провайдера фактично: {len(charged)}")

    ids = Counter(r.get("cache_key") for r in hits + misses if r.get("cache_key"))
    top = [(k, n) for k, n in ids.most_common(5) if n > 1]
    if top:
        print("найчастіше повторювані звернення (ключ кешу):")
        for k, n in top:
            print(f"  {k}  {n}")


SECTIONS = {
    "summary": summary,
    "slow": slow,
    "failed": failed,
    "repeated": repeated,
    "spend": spend,
    "cache": cache_report,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", nargs="?", default="logs/app.jsonl")
    parser.add_argument("--since", help="брати записи від цієї дати/часу (ISO), наприклад 2026-10-23")
    parser.add_argument("--section", choices=["all", *SECTIONS], default="all")
    args = parser.parse_args()

    path = Path(args.log)
    if not path.exists():
        print(f"журналу немає: {path}", file=sys.stderr)
        return 1
    records = load(path, args.since)

    names = list(SECTIONS) if args.section == "all" else [args.section]
    for name in names:
        print(f"\n=== {name}")
        SECTIONS[name](records)
    return 0


if __name__ == "__main__":
    sys.exit(main())

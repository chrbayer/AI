#!/usr/bin/env python3
"""Compare result files of run_eval.py as Markdown tables.

  report.py results/flash-high-*.json results/qwen4-moe-high-*.json
"""
import json, lzma, statistics as st, sys
from pathlib import Path


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def fmt(x, nd=1):
    return "–" if x is None else f"{x:.{nd}f}"


def load(paths):
    out = []
    for p in paths:
        raw = Path(p).read_bytes()
        r = json.loads(lzma.decompress(raw) if p.endswith(".xz") else raw)
        r["_path"] = p
        out.append(r)
    return out


def main(paths):
    res = load(paths)
    tasks = sorted({t for r in res for t in r["tasks"]})
    labels = [r["label"] for r in res]

    print("## Score per task (mean over runs, 0–100)\n")
    print("| task | " + " | ".join(labels) + " |")
    print("|---|" + "---:|" * len(res))
    for t in tasks:
        row = []
        for r in res:
            e = r["tasks"].get(t, [])
            sc = [x["score"] for x in e]
            row.append(f"{fmt(mean(sc))}" + (f" ({min(sc):.0f}–{max(sc):.0f})" if len(sc) > 1 else ""))
        print(f"| {t} | " + " | ".join(row) + " |")
    print("| **mean** | " + " | ".join(
        f"**{fmt(mean([x['score'] for e in r['tasks'].values() for x in e]))}**" for r in res) + " |")

    print("\n## Quality details (share of all runs)\n")
    print("| | " + " | ".join(labels) + " |")
    print("|---|" + "---:|" * len(res))

    def share(r, pred):
        code = [x for e in r["tasks"].values() for x in e if x.get("kind") != "review"]
        hits = [pred(x) for x in code]
        return f"{100 * sum(hits) / len(hits):.0f} %" if hits else "–"

    rows = [
        ("builds and runs the tests", lambda x: bool(x["grade"].get("tests", {}).get("total"))),
        ("all hidden tests pass", lambda x: bool(x["grade"].get("tests", {}).get("total"))
         and x["grade"]["tests"]["passed"] == x["grade"]["tests"]["total"]),
        ("sanitizers clean", lambda x: x["grade"].get("parts", {}).get("sanitizers") == 15),
        ("no warnings (gcc and clang)", lambda x: x["grade"].get("parts", {}).get("hygiene") == 10),
    ]
    for name, pred in rows:
        print(f"| {name} | " + " | ".join(share(r, pred) for r in res) + " |")
    rv = lambda r, k: mean([len(x["grade"].get(k, [])) for e in r["tasks"].values() for x in e if x.get("kind") == "review"])
    print("| review: bugs found / false alarms (mean) | " + " | ".join(
        f"{fmt(rv(r, 'found'))} / {fmt(rv(r, 'false_positives'))}" for r in res) + " |")
    sp = lambda r: mean([x["grade"].get("bench", {}).get("speedup") for e in r["tasks"].values() for x in e])
    print("| optimize: speedup (mean) | " + " | ".join(f"{fmt(sp(r))}×" for r in res) + " |")

    print("\n## Speed\n")
    print("| | " + " | ".join(labels) + " |")
    print("|---|" + "---:|" * len(res))
    allx = lambda r: [x for e in r["tasks"].values() for x in e]
    tot = lambda r: sum(x["t_total"] or 0 for x in allx(r))
    print("| wall time, all tasks and runs | " + " | ".join(f"{tot(r) / 60:.0f} min" for r in res) + " |")
    print("| time per task (mean) | " + " | ".join(f"{fmt(mean([x['t_total'] for x in allx(r)]), 0)} s" for r in res) + " |")
    ct = lambda r: mean([(x.get("usage") or {}).get("completion_tokens") for x in allx(r)])
    print("| output tokens per task (mean, thinking included) | " + " | ".join(fmt(ct(r), 0) for r in res) + " |")

    def decode(r):
        v = []
        for x in allx(r):
            u, tm = x.get("usage") or {}, x.get("timings") or {}
            if tm.get("predicted_per_second"):
                v.append(tm["predicted_per_second"])
            elif u.get("completion_tokens") and x.get("t_total") and x.get("t_first"):
                v.append(u["completion_tokens"] / max(0.1, x["t_total"] - x["t_first"]))
        return mean(v)
    print("| decode t/s (mean) | " + " | ".join(fmt(decode(r)) for r in res) + " |")
    def uncached(x):
        # a prompt mostly served from the server's prompt cache (a repeated run) says
        # nothing about prefill speed
        u = x.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        return cached < 0.5 * (u.get("prompt_tokens") or 1)
    ttft = lambda r, big: mean([x["t_first"] for e in r["tasks"].values() for x in e
                                if (x.get("kind") == "context") == big and uncached(x)])
    print("| first token, small tasks (mean) | " + " | ".join(f"{fmt(ttft(r, False))} s" for r in res) + " |")
    print("| first token, 28K/70K-token context tasks (mean, not cached) | " + " | ".join(f"{fmt(ttft(r, True))} s" for r in res) + " |")

    def prefill(r):
        v = [(x.get("timings") or {}).get("prompt_per_second") or
             ((x.get("usage") or {}).get("prompt_tokens", 0) / x["t_first"] if x.get("t_first") else None)
             for e in r["tasks"].values() for x in e if x.get("kind") == "context" and uncached(x)]
        return mean(v)
    print("| prefill t/s, context tasks (mean, not cached) | " + " | ".join(fmt(prefill(r), 0) for r in res) + " |")
    hits = lambda r: sum(not uncached(x) for x in allx(r))
    print("| answers with the prompt mostly from cache | " + " | ".join(str(hits(r)) for r in res) + " |")
    print("| scored points per hour | " + " | ".join(
        fmt(sum(x["score"] for x in allx(r)) / max(1e-9, tot(r) / 3600), 0) for r in res) + " |")

    print("\n## Runs\n")
    for r in res:
        print(f"- **{r['label']}**: model `{r['model']}`, {r['runs']} runs, effort {r.get('effort') or 'server default'}, "
              f"{r['started']} – {r.get('finished', '?')}. {r.get('note', '')} (`{r['_path']}`)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])

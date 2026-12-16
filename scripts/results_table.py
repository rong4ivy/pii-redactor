"""Print the results tables in docs/results.md from runs/results/*.json."""
import glob
import json
import sys

split = sys.argv[1]
names = sys.argv[2:]
print("| System | Recall direct % | Recall quasi % | Precision % | Leak rate % | Docs/s |")
print("|---|---|---|---|---|---|")
for name in names:
    files = sorted(glob.glob(f"runs/results/*-{name}-{split}.json"))
    if not files:
        print(f"| {name} | pending | | | | |")
        continue
    r = json.load(open(files[-1]))

    def fmt(k, r=r):
        if r[k] is None:
            return "–"
        lo, hi = r["ci"][k]
        return f"{r[k] * 100:.1f} ({lo * 100:.0f}–{hi * 100:.0f})"
    speed = f"{r['docs_per_second']:.0f}" if name != "api" else "–"
    print(f"| {name} | {fmt('recall_direct')} | {fmt('recall_quasi')} | {fmt('precision')} | "
          f"{fmt('leak_rate')} | {speed} |")

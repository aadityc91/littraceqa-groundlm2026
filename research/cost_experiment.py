"""Cost/recall tradeoff for the candidate page-selection strategies."""
import json
import sys
from pathlib import Path

ROOT = Path("/Users/aadityachauhan/workspace/littraceqa")
sys.path.insert(0, str(ROOT / "src"))
sys.argv = [sys.argv[0]]

exec(open(Path(__file__).parent / "pageselect_experiment.py").read().split(
    "STRATEGIES = {")[0])

# per-paper page-text size, as the evidence prompt would serialise it
sizes = []
for qid, pid, parsed, gpages in units:
    sizes.append(sum(len(pg["text"]) for pg in parsed["pages"]))
sizes.sort()
print("\n=== full-paper text size (chars) across the 97 units ===")
print(f"  median {sizes[len(sizes)//2]:,}   p90 {sizes[int(len(sizes)*.9)]:,}   "
      f"max {sizes[-1]:,}")
print(f"  => median ~{sizes[len(sizes)//2]//4:,} tokens, "
      f"p90 ~{sizes[int(len(sizes)*.9)]//4:,} tokens (4 chars/token)")

CURRENT = 4 * 4000  # 4 pages x 4000 chars, today's budget
print(f"\n  today's page budget: {CURRENT:,} chars (~{CURRENT//4:,} tokens)")


def union(*fns):
    return lambda q, p: set().union(*(f(q, p) for f in fns))


def capped_all(cap):
    """All pages, but each truncated — bounds the prompt on huge papers."""
    def f(q, p):
        return {pg["page"] for pg in p["pages"]}
    f.cap = cap
    return f


EXTRA = {
    "bm25-4 + dense-4 + anchors": union(lambda q, p: bm25_pages(q, p),
                                        lambda q, p: dense_pages(q, p),
                                        all_anchors),
    "bm25-4 + dense-2 + anchors": union(lambda q, p: bm25_pages(q, p),
                                        lambda q, p: dense_pages(q, p, n=2),
                                        all_anchors),
    "bm25-8 + anchors": union(lambda q, p: bm25_pages(q, p, n=8), all_anchors),
    "ALL pages": lambda q, p: {pg["page"] for pg in p["pages"]},
}

print("\n=== recall / cost ===")
print(f"{'strategy':30s} {'recall':>8s} {'all-gold':>9s} {'pages':>6s} "
      f"{'chars @4k/pg':>13s} {'chars @1.5k/pg':>15s}")
print("-" * 88)
for label, fn in EXTRA.items():
    rec, full, npg = [], 0, []
    for qid, pid, parsed, gpages in units:
        sel = fn(inputs[qid]["question"], parsed)
        by_page = {pg["page"]: pg["text"] for pg in parsed["pages"]}
        rec.append(len(gpages & sel) / len(gpages))
        full += (len(gpages & sel) / len(gpages) == 1.0)
        npg.append((len(sel),
                    sum(min(len(by_page.get(p, "")), 4000) for p in sel),
                    sum(min(len(by_page.get(p, "")), 1500) for p in sel)))
    n = len(units)
    print(f"{label:30s} {sum(rec)/n:7.1%} {full/n:8.1%} "
          f"{sum(x[0] for x in npg)/n:6.1f} "
          f"{sum(x[1] for x in npg)/n:13,.0f} {sum(x[2] for x in npg)/n:15,.0f}")

# how many units would a full-paper prompt actually be large for?
big = sum(1 for qid, pid, parsed, g in units
          if sum(min(len(pg["text"]), 4000) for pg in parsed["pages"]) > 60000)
print(f"\nunits whose full-paper prompt would exceed 60k chars (~15k tok): "
      f"{big}/{len(units)}")

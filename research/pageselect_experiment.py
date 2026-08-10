"""Page-selection recall experiment, isolated from stage-1 retrieval error.

Ground truth: for every (question, gold paper we actually predicted and parsed),
the set of gold evidence pages. Measures how often each candidate strategy puts
those pages in front of the evidence LLM. No LLM calls.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/Users/aadityachauhan/workspace/littraceqa")
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
import corpus  # noqa: E402
import run_stage2 as s2  # noqa: E402

K = 4
inputs = {i["query_id"]: i for i in corpus.load_jsonl(config.VALIDATION_INPUTS_PATH)}
gold = {json.loads(l)["query_id"]: json.loads(l)
        for l in open(ROOT / "data/data/validation.jsonl")}
# Pin to the artifact the paper measured on. The evaluation units depend on
# which papers stage 1c predicted, so this measurement is only comparable
# against the stage-1c run it was taken from; PAGESELECT_PREDS overrides.
import os
PREDS = ROOT / os.environ.get(
    "PAGESELECT_PREDS",
    "runs/history/stage1c_20260725T075938Z_39e3651-dirty.jsonl")
if not PREDS.exists():
    PREDS = ROOT / "runs/stage1c.jsonl"

preds = {}
for line in open(PREDS):
    r = json.loads(line)
    preds[r["query_id"]] = [p["paper_id"] for p in r["gold_papers"]]

# ---- evaluation units: (qid, paper) where the paper is gold AND predicted ----
units = []
for qid, g in gold.items():
    gp = {p["paper_id"] for p in g["gold_papers"]}
    ev_pages = defaultdict(set)
    for e in g.get("evidence", []):
        pg = (e.get("locator") or {}).get("page")
        if isinstance(pg, int):
            ev_pages[e["paper_id"]].add(pg)
    for pid, pages in ev_pages.items():
        if pid in gp and pid in preds.get(qid, []):
            parsed = s2.load_parsed(pid)
            if parsed:
                units.append((qid, pid, parsed, pages))
print(f"evaluation units (question x correctly-retrieved parsed gold paper): "
      f"{len(units)}\n")

# ---------------- strategies ----------------

_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
        "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}


def bm25_pages(q, parsed, n=K):
    return {p["page"] for p in s2.relevant_pages(q, parsed, n=n)}


def anchor_named_object(q, parsed):
    """Question names 'Table 3' / 'Figure 2' -> that object's caption page."""
    out = set()
    for kind, num in re.findall(r"\b(Table|Tab\.?|Figure|Fig\.?)\s*(\d+)", q, re.I):
        want = ("Table" if kind.lower().startswith("t") else "Figure") + f" {num}"
        for o in parsed["objects"]:
            if o["id"].lower() == want.lower():
                out.add(o["page"])
    return out


def anchor_equation(q, parsed):
    """Question names 'equation 6' -> pages carrying the '(6)' equation tag."""
    out = set()
    for num in re.findall(r"\b(?:equation|eq\.?)\s*\(?(\d+)\)?", q, re.I):
        pat = re.compile(rf"\(\s*{num}\s*\)")
        for pg in parsed["pages"]:
            if pat.search(pg["text"]):
                out.add(pg["page"])
    return out


def anchor_references(q, parsed):
    """Question asks about the Nth reference -> the bibliography pages."""
    m = re.search(r"\b(\d+)(?:st|nd|rd|th)\s+reference\b", q, re.I) or \
        re.search(r"\breference\s+(?:number\s+)?(\d+)\b", q, re.I)
    ordinal = None
    if m:
        ordinal = int(m.group(1))
    else:
        m2 = re.search(rf"\b({'|'.join(_ORD)})\s+reference\b", q, re.I)
        if m2:
            ordinal = _ORD[m2.group(1).lower()]
    if ordinal is None and not re.search(r"\breferences?\s+cited\b", q, re.I):
        return set()
    heading = re.compile(r"^\s*#*\s*\**\s*(References|Bibliography|REFERENCES)\b",
                         re.M)
    start = next((pg["page"] for pg in parsed["pages"]
                  if heading.search(pg["text"])), None)
    if start is None:
        return set()
    # a bibliography spans pages; an ordinal deep in the list may be overleaf
    span = 3 if (ordinal or 0) > 12 else 2
    return {p for p in range(start, start + span)
            if p <= max(pg["page"] for pg in parsed["pages"])}


def anchor_caption_match(q, parsed):
    """A distinctive question term appearing in an object's caption -> its page.
    Covers 'highest performance on the API-Bank benchmark' -> the table whose
    caption names API-Bank, which no question-vs-page-text scorer finds."""
    terms = [t for t in re.findall(r"[A-Za-z][\w.-]{2,}", q)
             if sum(c.isupper() for c in t) >= 2 or "-" in t]
    out = set()
    for o in parsed["objects"]:
        cap = o["caption"].lower()
        if any(t.lower() in cap for t in terms):
            out.add(o["page"])
    return out


def all_anchors(q, parsed):
    return (anchor_named_object(q, parsed) | anchor_equation(q, parsed)
            | anchor_references(q, parsed) | anchor_caption_match(q, parsed))


# ---------------- dense + hybrid ----------------
_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(config.DENSE_MODEL, device="cpu")
    return _MODEL


_PAGE_EMB = {}


def dense_rank(q, parsed):
    pid = parsed["paper_id"]
    if pid not in _PAGE_EMB:
        texts = [pg["text"][:2000] or "empty" for pg in parsed["pages"]]
        _PAGE_EMB[pid] = _model().encode(texts, normalize_embeddings=True,
                                         batch_size=16)
    qe = _model().encode([q], normalize_embeddings=True, prompt_name="query")[0]
    sims = _PAGE_EMB[pid] @ qe
    order = sorted(range(len(sims)), key=lambda i: -sims[i])
    return [parsed["pages"][i]["page"] for i in order]


def dense_pages(q, parsed, n=K):
    return set(dense_rank(q, parsed)[:n])


def bm25_rank(q, parsed):
    from rank_bm25 import BM25Okapi
    pages = parsed["pages"]
    tok = [s2._TOKEN.findall(pg["text"].lower()) or ["empty"] for pg in pages]
    scores = BM25Okapi(tok).get_scores(s2._TOKEN.findall(q.lower()))
    order = sorted(range(len(pages)), key=lambda i: -scores[i])
    return [pages[i]["page"] for i in order]


def rrf_pages(q, parsed, n=K, k=60):
    fused = defaultdict(float)
    for ranking in (bm25_rank(q, parsed), dense_rank(q, parsed)):
        for r, pg in enumerate(ranking, start=1):
            fused[pg] += 1.0 / (k + r)
    return set(sorted(fused, key=lambda p: -fused[p])[:n])


STRATEGIES = {
    "bm25 top-4 (current)":       lambda q, p: bm25_pages(q, p),
    "dense top-4":                lambda q, p: dense_pages(q, p),
    "RRF(bm25,dense) top-4":      lambda q, p: rrf_pages(q, p),
    "anchors only":               lambda q, p: all_anchors(q, p),
    "bm25 top-4 + anchors":       lambda q, p: bm25_pages(q, p) | all_anchors(q, p),
    "RRF top-4 + anchors":        lambda q, p: rrf_pages(q, p) | all_anchors(q, p),
    "ALL pages (long-context)":   lambda q, p: {pg["page"] for pg in p["pages"]},
}

rows = []
for label, fn in STRATEGIES.items():
    rec, full, npages = [], 0, []
    for qid, pid, parsed, gpages in units:
        sel = fn(inputs[qid]["question"], parsed)
        hit = len(gpages & sel) / len(gpages)
        rec.append(hit)
        full += (hit == 1.0)
        npages.append(len(sel))
    rows.append((label, sum(rec) / len(rec), full / len(units),
                 sum(npages) / len(npages)))

print(f"{'strategy':28s} {'gold-page recall':>16s} {'all-gold-pages':>15s} "
      f"{'avg pages shown':>16s}")
print("-" * 80)
for label, r, f, n in rows:
    print(f"{label:28s} {r:15.1%} {f:14.1%} {n:16.1f}")

print("\n--- per-unit detail for the previously zero-evidence questions ---")
for qid, pid, parsed, gpages in units:
    if qid not in ("q_002", "q_003", "q_014", "q_018", "q_027"):
        continue
    print(f"\n{qid} ({pid}, {parsed['n_pages']}p) gold pages {sorted(gpages)}")
    for label, fn in STRATEGIES.items():
        if label == "ALL pages (long-context)":
            continue
        sel = fn(inputs[qid]["question"], parsed)
        mark = "HIT " if gpages & sel else "miss"
        print(f"   {mark} {label:26s} -> {sorted(sel)[:9]}")

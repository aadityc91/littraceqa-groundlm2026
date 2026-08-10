"""Deep corpus-scan resolution: full-text verification of scan candidates.

Scan questions ("which CVPR 2025 papers cite UniAD...", "...mention MCTS in
their framework figure") can't be answered from abstracts. Pipeline:
  1. venue/year-filtered lexical candidates (wide)
  2. LLM abstract screen -> inclusive shortlist
  3. acquire + parse shortlist PDFs (direct url or proceedings resolver)
  4. deterministic text pre-check for named artifacts (e.g. 'UniAD' must
     appear in full text) -> then LLM full-text/caption check per survivor
  5. include/exclude with evidence locations (reused by stage 2)
"""
import json
import os
import re
import sys
import time
import urllib.request

import config
import families
import llm
import parse_pdfs
import proceedings
import retrieval

SCAN_CACHE = config.CACHE / "scan_results.json"

VENUES = ("ACL", "NAACL", "EMNLP", "NeurIPS", "ICLR", "ICML", "CVPR", "ICCV",
          "ECCV")  # ordered: venue pick must not depend on set iteration order


def _ensure_pdf(paper: dict) -> bool:
    pid = paper["paper_id"]
    pdf = config.ROOT / "pdfs" / f"{pid}.pdf"
    if pdf.exists():
        return True
    url = paper.get("pdf_url")
    data = None
    if url and url != "None" and "openreview.net" not in url:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=60).read()
        except Exception:
            data = None
        time.sleep(1.0)
    if data is None or not data.startswith(b"%PDF"):
        ourl = proceedings.resolve(paper)
        if ourl:
            try:
                data = proceedings._get(ourl)
            except Exception:
                data = None
            time.sleep(1.5)
    if data and data.startswith(b"%PDF"):
        # unique temp name: a shared one collides if this ever runs concurrently
        tmp = pdf.with_suffix(f".{os.getpid()}.tmp.pdf")
        tmp.write_bytes(data)  # atomic: a torn PDF passes exists() forever
        tmp.replace(pdf)
        return True
    return False


def _ensure_parsed(pid: str) -> dict | None:
    out = config.CACHE / "parsed" / f"{pid}.json"
    if out.exists():
        return json.loads(out.read_text())
    pdf = config.ROOT / "pdfs" / f"{pid}.pdf"
    if not pdf.exists():
        return None
    try:
        parsed = parse_pdfs.parse_pdf(pdf)
        import runlog
        runlog.atomic_write(out, json.dumps(parsed))
        return parsed
    except Exception as e:
        print(f"scan parse fail {pid}: {e}", file=sys.stderr)
        return None


_GENERIC = {"NAACL", "EMNLP", "CVPR", "ICCV", "ECCV", "ICLR", "ICML",
            "NEURIPS", "ACL", "LLM", "LLMS", "VLM", "VLMS", "MLLM", "MLLMS",
            "NLP", "GPU", "PDF"}


def _named_artifacts(question: str) -> list[str]:
    """Named entities the criterion requires to appear in the full text
    (e.g. 'UniAD', 'MCTS') — cheap deterministic pre-filter. Generic ML
    acronyms and venue/year glue ('CVPR2023') are excluded: they steered page
    selection toward pages that merely say 'LLM' the most."""
    return [m for m in re.findall(r"[A-Za-z][\w-]*", question)
            if sum(c.isupper() for c in m) >= 2 and len(m) >= 3
            and m.upper() not in _GENERIC
            and not re.fullmatch(r"[A-Za-z]+20\d\d", m)]


def _candidates(question, bm25, papers, paper_ids, n=60):
    venue = next((v for v in VENUES
                  if re.search(rf"\b{v}\b", question, re.IGNORECASE)), None)
    year_m = re.search(r"\b(202[3-6])\b", question)
    res = retrieval.retrieve_bm25(bm25, question, paper_ids, top_k=600)
    meta = {p["paper_id"]: p for p in papers}
    out = []
    for pid, _ in sorted(res.items(), key=lambda x: x[1]["rank"]):
        p = meta[pid]
        if venue and p["venue"] != venue:
            continue
        if year_m and str(p["year"]) != year_m.group(1):
            continue
        out.append(pid)
        if len(out) == n:
            break
    return out


def solve_deep(inp: dict, papers: list, bm25, paper_ids) -> tuple[list, list]:
    """Returns (paper_id list, evidence list in submission format)."""
    qid, q = inp["query_id"], inp["question"]
    meta = {p["paper_id"]: p for p in papers}
    cands = _candidates(q, bm25, papers, paper_ids)

    prompt = (
        "Shortlist candidate papers that COULD match the criterion, judging "
        "only by title+abstract. Be inclusive — full texts are checked later; "
        "exclude only clear mismatches.\n\n"
        f"Criterion: {q}\n\nCandidates:\n"
        + llm.format_candidates([meta[c] for c in cands], max_abs_words=40)
        + '\n\nReturn {"paper_ids": ["<id>", ...]} (up to 15).')
    try:
        short = [p for p in llm.ask_json(prompt, tag=f"scanshort_{qid}")
                 .get("paper_ids", []) if p in meta][:15]
    except Exception as e:
        print(f"scan shortlist fail {qid}: {e}", file=sys.stderr)
        short = cands[:10]

    artifacts = _named_artifacts(q)
    include, evidence = [], []
    for pid in short:
        if not _ensure_pdf(meta[pid]):
            continue
        parsed = _ensure_parsed(pid)
        if not parsed:
            continue
        full_text = "\n".join(pg["text"] for pg in parsed["pages"])
        if artifacts and not any(
                re.search(rf"(?<!\w){re.escape(a)}(?!\w)", full_text, re.I)
                for a in artifacts):
            continue  # required artifact never mentioned -> cheap exclude
        # criterion-relevant pages + caption index for the LLM check
        pages = sorted(
            parsed["pages"],
            key=lambda pg: -sum(pg["text"].lower().count(a.lower())
                                for a in artifacts) if artifacts else 0)[:3]
        obj_index = "\n".join(f"  {o['id']} (page {o['page']}): {o['caption'][:120]}"
                              for o in parsed["objects"]) or "  (none)"
        check = (
            "Decide whether this paper satisfies EVERY part of the criterion, "
            "using the excerpts. Answer strictly.\n\n"
            f"Criterion: {q}\n\nPaper: {meta[pid]['title_norm']}\n\n"
            f"Figures/Tables:\n{obj_index}\n\nExcerpts:\n"
            + "\n".join(f"--- page {pg['page']} ---\n{_excerpt(pg, artifacts)}"
                        for pg in pages)
            + '\n\nReturn {"include": true/false, "evidence": [{"source_type": '
            '"figure|table|text_span|citation_context", "page": <int>, '
            '"figure_id"/"table_id": "..." (if applicable)}]}')
        try:
            res = llm.ask_json(check, tag=f"scancheck_{qid}_{pid}")
        except Exception as e:
            print(f"scan check fail {qid} {pid}: {e}", file=sys.stderr)
            continue
        # strict boolean: ask_json's literal_eval fallback can yield the
        # STRING "false", which is truthy and would flip exclude to include
        if res.get("include") is True or str(res.get("include")).lower() == "true":
            include.append(pid)
            for ev in (res.get("evidence") or [])[:2]:
                st, page = ev.get("source_type"), ev.get("page")
                if st and page:
                    loc = {"page": page}
                    for k in ("table_id", "figure_id"):
                        if ev.get(k):
                            loc[k] = ev[k]
                    evidence.append({"paper_id": pid, "source_type": st,
                                     "locator": loc})
    if not include:
        include = short[:3]
    return include, evidence


def is_scan_question(inp: dict) -> bool:
    """Single routing predicate shared by stage-1c and this module (audit H3:
    routing and solving must use the identical condition)."""
    q = inp["question"]
    return families.is_corpus_scan(q) and len(families.method_mentions(q)) < 2


def _excerpt(pg: dict, artifacts: list[str], budget: int = 2000) -> str:
    """Excerpt centered on the first artifact hit: a fixed head slice hid
    artifact mentions in a page's second half even though the page was
    selected FOR containing them."""
    text = pg["text"]
    if len(text) <= budget:
        return text
    pos = -1
    for a in artifacts:
        m = re.search(rf"(?<!\w){re.escape(a)}(?!\w)", text, re.I)
        if m and (pos == -1 or m.start() < pos):
            pos = m.start()
    if pos <= budget // 3:
        return text[:budget]
    start = max(0, pos - budget // 3)
    return "..." + text[start:start + budget]


def run_all(inputs, papers, bm25, paper_ids) -> dict:
    """Resolve all scan questions; cache per-question so a dev-era cache never
    suppresses resolution of unseen (test) query_ids (audit finding H2)."""
    out = {}
    if SCAN_CACHE.exists():
        try:
            out = json.loads(SCAN_CACHE.read_text())
        except json.JSONDecodeError:  # torn write must not brick every run
            quarantine = SCAN_CACHE.with_suffix(".corrupt.json")
            SCAN_CACHE.rename(quarantine)
            print(f"scan cache corrupt — moved to {quarantine}, recomputing",
                  file=sys.stderr)
    import runlog
    for inp in inputs:
        if inp["query_id"] in out or not is_scan_question(inp):
            continue
        pids, ev = solve_deep(inp, papers, bm25, paper_ids)
        out[inp["query_id"]] = {"papers": pids, "evidence": ev}
        # flush per question: each deep scan is many LLM calls; a kill after
        # N-1 of N must not discard hours of finished work
        runlog.atomic_write(SCAN_CACHE, json.dumps(out))
    return out

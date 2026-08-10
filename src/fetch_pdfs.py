"""Fetch PDFs for papers referenced by current predictions (and, on a dev run,
the dev gold sets).

Downloads to pdfs/{paper_id}.pdf with polite rate limiting; skips existing.

This is a REQUIRED step between stage 1c and stage 2 — stage 2 has no
acquisition path of its own and silently emits no evidence for a paper it cannot
parse. On a tagged (test) run it must be pointed at the tagged predictions:

    python src/fetch_pdfs.py --tag test    # reads runs/stage1c_test.jsonl
    python src/parse_pdfs.py               # then parse whatever arrived
"""
import argparse
import json
import sys
import time
import urllib.request

import config

PDF_DIR = config.ROOT / "pdfs"


def wanted_paper_ids(papers_path=None, tag: str = "",
                     include_dev_gold: bool | None = None) -> list[str]:
    """Paper ids to acquire. `include_dev_gold` defaults to True only for an
    untagged (dev) run — a test run must not spend its fetch budget on dev
    papers, and previously the dev-gold list was unconditional while the
    predictions path was hard-coded to the untagged filename, so a tagged run
    fetched nothing it actually needed."""
    if include_dev_gold is None:
        include_dev_gold = not (tag or papers_path)
    ids = []
    pred_path = (config.RUNS / f"stage1c{f'_{tag}' if tag else ''}.jsonl"
                 if papers_path is None else config.ROOT / papers_path)
    if pred_path.exists():
        for line in pred_path.open():
            ids += [p["paper_id"] for p in json.loads(line)["gold_papers"]]
    else:
        print(f"WARNING: {pred_path} does not exist — no predicted papers to "
              "fetch. Run stage 1c first.", file=sys.stderr)
    if include_dev_gold and config.VALIDATION_PATH.exists():
        for line in config.VALIDATION_PATH.open():
            ids += [p["paper_id"] for p in json.loads(line)["gold_papers"]]
    return list(dict.fromkeys(ids))


def _norm_title(t: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]", "", t.lower())


def _title_match(a: str, b: str) -> bool:
    """Exact normalized match, or high token-set Jaccard — camera-ready vs
    arXiv titles drift by a word ('Task in DETRs' vs 'Task of DETRs')."""
    import re
    if _norm_title(a) == _norm_title(b):
        return True
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return False
    return len(ta & tb) / len(ta | tb) >= 0.75


def arxiv_fetch(paper: dict) -> bytes | None:
    """Resolve a paper on arXiv by exact-ish title match and fetch its PDF.
    export.arxiv.org etiquette: >= 3s between requests."""
    import re
    import urllib.parse
    from corpus import normalize_title
    title = normalize_title(paper["title"])
    content_words = [w for w in re.findall(r"[A-Za-z0-9]{3,}", title)
                     if w.lower() not in ("the", "and", "for", "with", "via")][:8]
    queries = [f'ti:"{title}"',
               " AND ".join(f"ti:{w}" for w in content_words)]
    entries = []
    for q in queries:
        url = ("https://export.arxiv.org/api/query?search_query="
               + urllib.parse.quote(q) + "&max_results=10")
        xml = _get_with_backoff(url).decode()
        entries = re.findall(
            r"<entry>.*?<id>http://arxiv.org/abs/([^<]+)</id>.*?<title>(.*?)</title>",
            xml, re.DOTALL)
        if any(_title_match(t, title) for _, t in entries):
            break
        time.sleep(3.5)
    for aid, atitle in entries:
        if _title_match(atitle, title):
            time.sleep(8.0)
            data = _get_with_backoff(f"https://arxiv.org/pdf/{aid}")
            if data.startswith(b"%PDF"):
                return data
    return None


def _get_with_backoff(url: str, tries: int = 4) -> bytes:
    """GET with exponential backoff on 429/5xx (arXiv throttles bursts hard)."""
    delay = 60.0
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return urllib.request.urlopen(req, timeout=120).read()
        except Exception as e:
            code = getattr(e, "code", None)
            if attempt == tries - 1 or code not in (429, 500, 502, 503):
                raise
            print(f"  backoff {delay:.0f}s after {code} for {url[:60]}",
                  file=sys.stderr)
            time.sleep(delay)
            delay *= 2


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fetch PDFs for predicted papers")
    ap.add_argument("--tag", default="",
                    help="read runs/stage1c_<tag>.jsonl instead of stage1c.jsonl")
    ap.add_argument("--papers", default=None,
                    help="explicit predictions JSONL to take paper_ids from")
    ap.add_argument("--include-dev-gold", action="store_true", default=None,
                    help="also fetch dev gold papers (default: only on an "
                         "untagged dev run)")
    args = ap.parse_args(argv)

    PDF_DIR.mkdir(exist_ok=True)
    meta = {}
    for line in config.POOL_PATH.open():
        p = json.loads(line)
        meta[p["paper_id"]] = p

    ids = [pid for pid in wanted_paper_ids(args.papers, args.tag,
                                           args.include_dev_gold)
           if pid in meta]
    todo = [pid for pid in ids if not (PDF_DIR / f"{pid}.pdf").exists()]
    print(f"{len(ids)} papers wanted, {len(todo)} to fetch")

    failures = []
    for n, pid in enumerate(todo, 1):
        url = meta[pid].get("pdf_url")
        data = None
        err = "no pdf_url"
        if url and url != "None" and "openreview.net" not in url:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                data = urllib.request.urlopen(req, timeout=60).read()
                if not data.startswith(b"%PDF"):
                    data, err = None, "not a PDF"
            except Exception as e:
                data, err = None, str(e)[:120]
            time.sleep(1.0)
        if data is None:  # openreview (Cloudflare-blocked) or direct failure
            # Official proceedings mirror BEFORE arXiv. An arXiv preprint is a
            # different document: gold pages agree ~41% on arXiv substitutes vs
            # ~69-76% on the official copy the annotators used, and `page` is
            # part of the scored evidence key. Trying arXiv first also burned
            # its 8s/paper rate limit on PDFs that the separate proceedings
            # pass then overwrote.
            import proceedings  # local: proceedings imports from this module
            try:
                ourl = proceedings.resolve(meta[pid])
                if ourl:
                    data = proceedings._get(ourl)
                    if not data.startswith(b"%PDF"):
                        data, err = None, "mirror: not a PDF"
                    else:
                        err = None
                    time.sleep(1.5)
            except Exception as e:
                data, err = None, f"mirror: {str(e)[:120]}"
        if data is None:  # last resort: a preprint substitute beats no PDF,
            try:         # but its page numbers are usually not gold's
                data = arxiv_fetch(meta[pid])
                err = err if data else "no arXiv title match"
                if data:
                    print(f"  NOTE {pid}: arXiv substitute — page locators from "
                          "this copy are unreliable", file=sys.stderr)
            except Exception as e:
                data, err = None, f"arxiv: {str(e)[:120]}"
            time.sleep(8.0)
        if data:
            (PDF_DIR / f"{pid}.pdf").write_bytes(data)
            print(f"[{n}/{len(todo)}] {pid} ok ({len(data)//1024} KB)")
        else:
            failures.append((pid, err))
            print(f"[{n}/{len(todo)}] {pid} FAIL: {err}", file=sys.stderr)

    print(f"\ndone: {len(todo) - len(failures)} fetched, {len(failures)} failures")
    for pid, err in failures:
        print(f"  FAIL {pid}: {err} ({meta[pid].get('pdf_url')})")


if __name__ == "__main__":
    main()

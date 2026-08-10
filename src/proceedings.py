"""Resolve official conference-proceedings PDFs for ICLR/NeurIPS/ICML 2025.

OpenReview blocks scripted fetches, but the official proceedings mirrors do
not: proceedings.iclr.cc and papers.nips.cc share one structure (index page
links hash/<h>-Abstract-*.html with the title as anchor text; PDF lives at
file/<h>-Paper-*.pdf), and ICML 2025 is PMLR v267 with direct PDF links.
Official versions also carry the pagination gold locators were annotated on —
replacing arXiv substitutes attacks the page-noise term of evidence F1.
"""
import json
import re
import sys
import time
import urllib.request

import config
from corpus import normalize_title
from fetch_pdfs import _title_match

IDX = config.CACHE / "proceedings"

INDEXES = {
    "ICLR": "https://proceedings.iclr.cc/paper/2025",
    "NeurIPS": "https://papers.nips.cc/paper_files/paper/2025",
    "ICML": "https://proceedings.mlr.press/v267/",
}
BASE = {"ICLR": "https://proceedings.iclr.cc",
        "NeurIPS": "https://papers.nips.cc"}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=120).read()


def _index_html(venue: str) -> str:
    IDX.mkdir(parents=True, exist_ok=True)
    path = IDX / f"{venue.lower()}_2025.html"
    if not path.exists():
        path.write_bytes(_get(INDEXES[venue]))
    return path.read_text(errors="replace")


def title_to_pdf(venue: str) -> dict[str, str]:
    """{normalized title: official pdf url} for one venue's 2025 proceedings."""
    IDX.mkdir(parents=True, exist_ok=True)
    cache = IDX / f"{venue.lower()}_map.json"
    if cache.exists():
        return json.loads(cache.read_text())
    html = _index_html(venue)
    out = {}
    if venue in ("ICLR", "NeurIPS"):
        for href, title in re.findall(
                r'href="([^"]*paper_files[^"]*Abstract[^"]*\.html)"[^>]*>([^<]{5,300})<',
                html):
            pdf = BASE[venue] + href.replace("/hash/", "/file/").replace(
                "-Abstract-", "-Paper-").replace(".html", ".pdf")
            out[normalize_title(title)] = pdf
    else:  # PMLR: title <p class="title"> precedes the pdf link
        for block in re.split(r'<div class="paper">', html)[1:]:
            tm = re.search(r'class="title">([^<]{5,300})<', block)
            pm = re.search(r'href="(https://raw\.githubusercontent\.com[^"]+\.pdf)"',
                           block)
            if tm and pm:
                out[normalize_title(tm.group(1))] = pm.group(1)
    cache.write_text(json.dumps(out))
    return out


def resolve(paper: dict) -> str | None:
    venue = paper.get("venue")
    if venue not in INDEXES or str(paper.get("year")) != "2025":
        return None
    mapping = title_to_pdf(venue)
    want = normalize_title(paper["title"])
    if want in mapping:
        return mapping[want]
    for t, url in mapping.items():
        if _title_match(t, want):
            return url
    return None


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        description="Replace fetched PDFs with official 2025 proceedings copies")
    ap.add_argument("--tag", default="",
                    help="read runs/stage1c_<tag>.jsonl (REQUIRED on a test run: "
                         "without it this officializes dev papers and ignores "
                         "the test predictions entirely)")
    ap.add_argument("--papers", default=None,
                    help="explicit predictions JSONL to take paper_ids from")
    args = ap.parse_args(argv)

    meta = {}
    for line in config.POOL_PATH.open():
        p = json.loads(line)
        meta[p["paper_id"]] = p

    import fetch_pdfs
    wanted = fetch_pdfs.wanted_paper_ids(args.papers, args.tag)
    targets = [pid for pid in wanted
               if pid in meta and meta[pid].get("venue") in INDEXES
               and str(meta[pid].get("year")) == "2025"]
    print(f"{len(targets)} ICLR/NeurIPS/ICML 2025 papers to officialize")

    replaced, missing = 0, []
    for pid in targets:
        url = resolve(meta[pid])
        if not url:
            missing.append((pid, "no proceedings match"))
            continue
        try:
            data = _get(url)
            if not data.startswith(b"%PDF"):
                raise ValueError("not a PDF")
            (config.ROOT / "pdfs" / f"{pid}.pdf").write_bytes(data)
            replaced += 1
            # purge stale caches tied to the old PDF bytes
            (config.CACHE / "parsed" / f"{pid}.json").unlink(missing_ok=True)
            for img in (config.CACHE / "pageimg").glob(f"{pid}_*"):
                img.unlink()
            # cache files carry the generation prefix (g2_vlm_...); a bare
            # vlm_* glob matched nothing and left stale transcripts live —
            # and the VLM cache key hashes only the prompt, not the image
            for c in (config.CACHE / "llm").glob(f"*vlm_{pid}_*"):
                c.unlink()
            # scan results embed page numbers from the old pagination
            (config.CACHE / "scan_results.json").unlink(missing_ok=True)
            print(f"official: {pid} ({len(data)//1024} KB)")
        except Exception as e:
            missing.append((pid, str(e)[:100]))
        time.sleep(1.5)

    print(f"\nreplaced {replaced}/{len(targets)}; {len(missing)} unresolved:")
    for pid, err in missing:
        print(f"  {pid}: {err} | {meta[pid]['title'][:60]}")


if __name__ == "__main__":
    main()

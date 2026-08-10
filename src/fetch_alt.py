"""Fetch ALTERNATE (arXiv) versions of papers whose primary PDF is official.

Gold locators are annotated against mixed PDF versions per paper, so answer
synthesis wants both versions' tables available. Primary stays official
(pdfs/); arXiv preprints go to pdfs_alt/ and parse to cache/parsed_alt/.
"""
import json
import sys
import time

import config
import fetch_pdfs
import parse_pdfs

ALT_PDF = config.ROOT / "pdfs_alt"
ALT_PARSED = config.CACHE / "parsed_alt"

VENUES = {"ICLR", "NeurIPS", "ICML"}  # the officialized set


def main():
    ALT_PDF.mkdir(exist_ok=True)
    ALT_PARSED.mkdir(parents=True, exist_ok=True)
    meta = {}
    for line in config.POOL_PATH.open():
        p = json.loads(line)
        meta[p["paper_id"]] = p

    targets = [pid for pid in fetch_pdfs.wanted_paper_ids()
               if meta[pid].get("venue") in VENUES
               and (config.ROOT / "pdfs" / f"{pid}.pdf").exists()
               and not (ALT_PDF / f"{pid}.pdf").exists()]
    print(f"{len(targets)} alt versions to fetch")

    got = 0
    for n, pid in enumerate(targets, 1):
        try:
            data = fetch_pdfs.arxiv_fetch(meta[pid])
            if data:
                (ALT_PDF / f"{pid}.pdf").write_bytes(data)
                got += 1
                print(f"[{n}/{len(targets)}] {pid} ok")
            else:
                print(f"[{n}/{len(targets)}] {pid} no arXiv version")
        except Exception as e:
            print(f"[{n}/{len(targets)}] {pid} ERR {str(e)[:90]}", file=sys.stderr)
        time.sleep(8.0)

    print(f"fetched {got}; parsing...")
    done = 0
    for path in sorted(ALT_PDF.glob("*.pdf")):
        out = ALT_PARSED / f"{path.stem}.json"
        if out.exists():
            done += 1
            continue
        try:
            out.write_text(json.dumps(parse_pdfs.parse_pdf(path)))
            done += 1
        except Exception as e:
            print(f"parse fail {path.stem}: {e}", file=sys.stderr)
    print(f"alt parsed: {done}")


if __name__ == "__main__":
    main()

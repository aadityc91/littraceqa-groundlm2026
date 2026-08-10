"""Location-preserving PDF parsing: per-page text + table/figure caption index.

Output: cache/parsed/{paper_id}.json
  {"paper_id", "n_pages",
   "pages":   [{"page": 1-indexed, "text": str}],   # column-ordered markdown
   "objects": [{"type": "table"|"figure", "id": "Table 4", "page": int,
                "caption": str}]}

Gold locators are (page, "Table N"/"Figure N"). Caption detection runs on the
raw text layer (loose regex: Table/TABLE/Tab./Figure/Fig., arabic or roman
numbers, caption text allowed on the following line); page body text comes
from pymupdf4llm so two-column reading order is correct. Page numbering is
1-indexed PDF order (validated against dev gold in verify_locators()).
"""
import json
import re
import sys

import fitz

import config

PDF_DIR = config.ROOT / "pdfs"
PARSED = config.CACHE / "parsed"

_CAPTION_STRICT = re.compile(
    r"^(Table|Tab\.?|Figure|Fig\.?)\s+(\d+[a-z]?|[IVX]{1,5})\s*[:.](\s|$)",
    re.IGNORECASE)
_CAPTION_LOOSE = re.compile(
    r"^(Table|Tab\.?|Figure|Fig\.?)\s+(\d+[a-z]?|[IVX]{1,5})\s*(\s|$)",
    re.IGNORECASE)

_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}


def _roman_to_int(s: str) -> int | None:
    s = s.lower()
    if not all(c in _ROMAN for c in s):
        return None
    total = 0
    for i, c in enumerate(s):
        v = _ROMAN[c]
        total += -v if i + 1 < len(s) and _ROMAN[s[i + 1]] > v else v
    return total


def _detect_objects(pno: int, raw_text: str, objects: list, seen: set,
                    strict: bool = True):
    """Caption lines with a ':' or '.' separator ('Table 4: ...') are true
    captions; separator-less matches ('Table 4 shows...') are usually inline
    references, so they are only accepted in a second, loose pass for object
    ids the strict pass never found (audit finding H1)."""
    pattern = _CAPTION_STRICT if strict else _CAPTION_LOOSE
    lines = raw_text.splitlines()
    for i, raw_line in enumerate(lines):
        line = raw_line.strip()
        m = pattern.match(line)
        if not m:
            continue
        kind = "table" if m.group(1).lower().startswith("t") else "figure"
        num = m.group(2)
        if not num.isdigit() and not re.fullmatch(r"\d+[a-z]", num):
            val = _roman_to_int(num)
            if val is None:
                continue
            num = str(val)
        obj_id = f"{'Table' if kind == 'table' else 'Figure'} {num}"
        key = (kind, obj_id)
        if key in seen:  # keep first occurrence (the caption proper)
            continue
        seen.add(key)
        caption = line
        if len(caption) < 15 and i + 1 < len(lines):  # caption text on next line
            caption = f"{caption} {lines[i + 1].strip()}"
        objects.append({"type": kind, "id": obj_id, "page": pno,
                        "caption": caption[:400]})


def parse_pdf(path) -> dict:
    import pymupdf4llm
    doc = fitz.open(path)
    objects, seen = [], set()
    raw_pages = [page.get_text("text").replace("\x00", "") for page in doc]
    for pno, raw in enumerate(raw_pages, start=1):
        _detect_objects(pno, raw, objects, seen, strict=True)
    for pno, raw in enumerate(raw_pages, start=1):  # loose fallback pass
        _detect_objects(pno, raw, objects, seen, strict=False)
    objects.sort(key=lambda o: (o["page"], o["id"]))
    try:
        chunks = pymupdf4llm.to_markdown(doc, page_chunks=True,
                                         show_progress=False)
        pages = [{"page": i + 1, "text": (c.get("text") or "").replace("\x00", "")}
                 for i, c in enumerate(chunks)]
    except Exception as e:
        print(f"pymupdf4llm fallback for {path.stem}: {e}", file=sys.stderr)
        pages = [{"page": pno, "text": page.get_text("text").replace("\x00", "")}
                 for pno, page in enumerate(doc, start=1)]
    n_pages = len(pages)
    doc.close()
    return {"paper_id": path.stem, "n_pages": n_pages,
            "pages": pages, "objects": objects}


def parse_all():
    PARSED.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    done = 0
    for path in pdfs:
        out = PARSED / f"{path.stem}.json"
        if out.exists():
            done += 1
            continue
        try:
            import runlog  # atomic: torn parse JSON must not be cached
            runlog.atomic_write(out, json.dumps(parse_pdf(path)))
            done += 1
        except Exception as e:
            print(f"PARSE FAIL {path.stem}: {e}", file=sys.stderr)
    print(f"parsed {done}/{len(pdfs)} PDFs")


def verify_locators():
    """Check dev gold (page, table/figure id) locators against parsed captions
    to validate the page-numbering convention."""
    gold = [json.loads(l) for l in config.VALIDATION_PATH.open()]
    total = found = page_match = 0
    for g in gold:
        for ev in g.get("evidence", []):
            loc = ev.get("locator") or {}
            obj_id = loc.get("table_id") or loc.get("figure_id")
            if not obj_id or not loc.get("page"):
                continue
            total += 1
            parsed_path = PARSED / f"{ev['paper_id']}.json"
            if not parsed_path.exists():
                continue
            parsed = json.loads(parsed_path.read_text())
            hit = next((o for o in parsed["objects"]
                        if o["id"].lower() == str(obj_id).lower()), None)
            if hit:
                found += 1
                if hit["page"] == loc["page"]:
                    page_match += 1
    print(f"gold table/figure locators: {total}; caption found: {found}; "
          f"page agrees: {page_match}")


if __name__ == "__main__":
    parse_all()
    verify_locators()

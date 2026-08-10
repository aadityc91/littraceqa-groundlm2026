"""VLM table/figure transcription from rendered page images.

Rationale (ACL 2025 XLLM benchmark): VLMs beat CV table pipelines on CELL
CONTENT, which is what our metrics score; PyMuPDF's text layer has the right
characters in the wrong arrangement. So: render the object's page to PNG, have
claude read it, transcribe the one object, then verify every numeric token the
VLM emitted against the page's raw character set (catches digit hallucination
for free). Cached per (paper_id, object_id).
"""
import json
import os
import re
import sys
import threading

import fitz

import config
import llm

PAGE_IMG = config.CACHE / "pageimg"

# MuPDF documents no thread support; stage 2 calls into fitz from 4 worker
# threads. CLI latency dominates, so serializing all fitz work costs nothing.
_FITZ_LOCK = threading.Lock()

_NUM = re.compile(r"\d+(?:\.\d+)?")


def _pdf_path(paper_id: str, alt: bool):
    return config.ROOT / ("pdfs_alt" if alt else "pdfs") / f"{paper_id}.pdf"


def render_page(paper_id: str, page: int, dpi: int = 180, alt: bool = False) -> str:
    PAGE_IMG.mkdir(parents=True, exist_ok=True)
    tag = "alt_" if alt else ""
    out = PAGE_IMG / f"{tag}{paper_id}_p{page}_{dpi}.png"
    if not out.exists():
        # Unique temp name AND replace inside the lock: two workers can want the
        # same page at once, and a shared temp path let the second one publish
        # (or unlink) the first one's file — the loser raised FileNotFoundError.
        tmp = out.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp.png")
        with _FITZ_LOCK:
            doc = fitz.open(_pdf_path(paper_id, alt))
            pix = doc[page - 1].get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72))
            pix.save(str(tmp))  # atomic: a killed run must not cache a torn PNG
            doc.close()
            tmp.replace(out)
    return str(out)


def _page_number_tokens(paper_id: str, page: int, alt: bool = False) -> set[str]:
    with _FITZ_LOCK:
        doc = fitz.open(_pdf_path(paper_id, alt))
        text = doc[page - 1].get_text("text")
        doc.close()
    return set(_NUM.findall(text.replace(",", "")))


def _verify(transcript: dict, page_tokens: set[str]) -> float:
    """Fraction of transcript numerics present in the page's character set.
    Thousands separators are stripped on the transcript side (digit,digit only,
    so JSON syntax commas are untouched) to mirror the page-side stripping."""
    # ensure_ascii=False is load-bearing: escaped non-ASCII (±, −...)
    # otherwise contributes its hex digits as phantom "numbers" that can never
    # be on the page, and − merges with the value it precedes.
    blob = re.sub(r"(?<=\d),(?=\d)",
                  "", json.dumps(transcript, ensure_ascii=False))
    nums = _NUM.findall(blob)
    if not nums:
        return 1.0
    return sum(n in page_tokens for n in nums) / len(nums)


def transcribe(paper_id: str, obj: dict, alt: bool = False) -> dict | None:
    """obj: {"type": "table"|"figure", "id": "Table 4", "page": int,
    "caption": str}. Returns {"id", "page", "markdown"|..., "verified": float}."""
    page = obj["page"]
    best = None  # keep the best-so-far transcript across DPI attempts (M6)
    for dpi in (180, 250):
        img = render_page(paper_id, page, dpi=dpi, alt=alt)
        if obj["type"] == "table":
            job = (f"Transcribe {obj['id']} COMPLETELY to a JSON object "
                   '{"headers": [...], "rows": [[...], ...]}. Combine '
                   "multi-level headers with ' / '. Reproduce every cell "
                   "exactly as printed (including ±, dashes for missing). Do "
                   "not round, correct, or infer values. Mark bolded cells by "
                   "appending '**'. Use '?' for unreadable cells.")
        else:
            job = (f"Describe {obj['id']} precisely: axes/labels, legend "
                   "entries, and EXACT printed numbers (annotations, tick "
                   "values, data labels). Return JSON "
                   '{"description": "...", "printed_values": {"label": value}}.')
        prompt = (
            f"Read the image file page.png in your working directory — it is "
            f"page {page} of the research paper '{paper_id}', containing "
            f"{obj['id']} (caption: {obj['caption'][:150]}).\n"
            + job)
        try:
            res = llm.ask_json(prompt,
                               tag=f"vlm_{'alt_' if alt else ''}{paper_id}_"
                                   f"{obj['id'].replace(' ', '')}_{dpi}",
                               image=img)
        except Exception as e:
            print(f"  VLM fail {paper_id} {obj['id']}: {e}", file=sys.stderr)
            return best
        score = _verify(res, _page_number_tokens(paper_id, page, alt=alt))
        cur = {"id": obj["id"], "page": page, "content": res,
               "verified": round(score, 3)}
        if best is None or cur["verified"] > best["verified"]:
            best = cur
        if score >= 0.8 or obj["type"] == "figure":
            return cur
        # low verification -> retry once at higher DPI
    return best

"""Page selection for the evidence call, plus deterministic structural anchors.

Measured on 97 (question, correctly-retrieved gold paper) units — see
docs/page-selection-review.md and research/pageselect_experiment.py:

    BM25 top-4 (the old policy)   52.6% gold-page recall
    dense top-4                   40.2%
    RRF(BM25, dense) top-4        53.6%
    anchors only                  42.8%   (3.7 pages)
    BM25-4 + anchors              65.5%
    all pages                    100.0%   (23.5 pages, ~19k tokens median)

Conditional on the gold page being present the evidence stage was already 94%
accurate (45/48), so the whole evidence-F1 deficit was this recall ceiling.
Hence the policy: show everything, in document order, and keep the cheap
anchors for the papers too long to show whole.

Anchors also cover a class no retrieval method reaches at all — a question that
addresses its target by ORDINAL or NUMBER ("the 24th reference", "equation 6")
shares almost no vocabulary with the page holding the answer.
"""
import re

PAGE_CAP = 40        # pages shown whole; beyond this, fall back to anchors+BM25
PAGE_CHARS = 4000    # per-page truncation used by the caller

_ORDINAL_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
                  "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
                  "tenth": 10, "eleventh": 11, "twelfth": 12}

_REF_HEADING = re.compile(
    r"^\s*#*\s*\**\s*(References|Bibliography|REFERENCES|BIBLIOGRAPHY)\b", re.M)
_TOKEN = re.compile(r"\w+")


# ---------------------------------------------------------------- anchors

def anchor_named_object(question: str, parsed: dict) -> set[int]:
    """'Table 3' / 'Figure 2' in the question -> that object's caption page,
    taken from the parse's own object index (which page ranking ignored)."""
    out = set()
    for kind, num in re.findall(r"\b(Table|Tab\.?|Figure|Fig\.?)\s*(\d+)",
                                question, re.I):
        want = ("Table" if kind.lower().startswith("t") else "Figure") + f" {num}"
        for o in parsed["objects"]:
            if o["id"].lower() == want.lower():
                out.add(o["page"])
    return out


def anchor_equation(question: str, parsed: dict) -> set[int]:
    """'equation 6' -> pages carrying the '(6)' equation tag."""
    out = set()
    for num in re.findall(r"\b(?:equation|eq\.?)\s*\(?(\d+)\)?", question, re.I):
        tag = re.compile(rf"\(\s*{num}\s*\)")
        for pg in parsed["pages"]:
            if tag.search(pg["text"]):
                out.add(pg["page"])
    return out


def anchor_caption_match(question: str, parsed: dict) -> set[int]:
    """A distinctive question term appearing in an object's CAPTION -> its page.
    Covers 'highest performance on the API-Bank benchmark', where the benchmark
    name lives in a table caption and never in prose a page scorer ranks."""
    terms = [t for t in re.findall(r"[A-Za-z][\w.-]{2,}", question)
             if sum(c.isupper() for c in t) >= 2 or "-" in t]
    out = set()
    for o in parsed["objects"]:
        cap = o["caption"].lower()
        if any(t.lower() in cap for t in terms):
            out.add(o["page"])
    return out


def references_start(parsed: dict) -> int | None:
    m = next((pg["page"] for pg in parsed["pages"]
              if _REF_HEADING.search(pg["text"])), None)
    return m


def anchor_references(question: str, parsed: dict) -> set[int]:
    """Ordinal-reference questions -> the bibliography pages."""
    if reference_ordinal(question) is None and \
            not re.search(r"\breferences?\s+cited\b", question, re.I):
        return set()
    start = references_start(parsed)
    if start is None:
        return set()
    last = max(pg["page"] for pg in parsed["pages"])
    ordinal = reference_ordinal(question) or 0
    span = 3 if ordinal > 12 else 2   # a deep ordinal is likely overleaf
    return {p for p in range(start, start + span) if p <= last}


def anchor_pages(question: str, parsed: dict) -> set[int]:
    return (anchor_named_object(question, parsed)
            | anchor_equation(question, parsed)
            | anchor_references(question, parsed)
            | anchor_caption_match(question, parsed))


# ------------------------------------------------- ordinal reference lookup

def reference_ordinal(question: str) -> int | None:
    """The N in 'the 24th reference', 'reference 24', 'the third reference'."""
    m = (re.search(r"\b(\d+)(?:st|nd|rd|th)\s+reference\b", question, re.I)
         or re.search(r"\breference\s+(?:number\s+)?(\d+)\b", question, re.I))
    if m:
        return int(m.group(1))
    m = re.search(rf"\b({'|'.join(_ORDINAL_WORDS)})\s+reference\b",
                  question, re.I)
    return _ORDINAL_WORDS[m.group(1).lower()] if m else None


def reference_entries(parsed: dict) -> list[dict]:
    """The bibliography as an ordered list of {n, page, text}.

    Numbered lists ('[24] Freda Shi, ...') are indexed by their printed marker;
    an unnumbered (author-year) list falls back to positional order. Turning the
    bibliography into an addressable array is what makes an ordinal question a
    lookup instead of a retrieval problem.
    """
    start = references_start(parsed)
    if start is None:
        return []
    tail = [pg for pg in parsed["pages"] if pg["page"] >= start]
    entries: list[dict] = []
    for pg in tail:
        text = pg["text"]
        if pg["page"] == start:
            text = text[_REF_HEADING.search(text).start():]
        marks = list(re.finditer(r"\[(\d+)\]", text))
        for i, m in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
            body = re.sub(r"\s+", " ", text[m.end():end]).strip(" .-–—")
            if body:
                entries.append({"n": int(m.group(1)), "page": pg["page"],
                                "text": body[:400]})
    if len(entries) >= 3:
        # printed markers win; keep the first occurrence of each number so a
        # later in-text '[7]' citation cannot overwrite the real entry
        seen, out = set(), []
        for e in sorted(entries, key=lambda e: (e["n"], e["page"])):
            if e["n"] not in seen:
                seen.add(e["n"])
                out.append(e)
        return out
    # unnumbered bibliography: split on bullet/blank-line boundaries
    out = []
    for pg in tail:
        text = pg["text"]
        if pg["page"] == start:
            text = text[_REF_HEADING.search(text).start():]
            text = _REF_HEADING.sub("", text, count=1)
        for chunk in re.split(r"\n\s*(?:-\s+|\n)", text):
            body = re.sub(r"\s+", " ", chunk).strip(" .-–—")
            if len(body) > 40:
                out.append({"n": len(out) + 1, "page": pg["page"],
                            "text": body[:400]})
    return out


def resolve_reference(question: str, parsed: dict) -> dict | None:
    """The bibliography entry a question addresses by ordinal, if any."""
    n = reference_ordinal(question)
    if n is None:
        return None
    for e in reference_entries(parsed):
        if e["n"] == n:
            return e
    return None


_ASKS_ABOUT_REFS = re.compile(
    r"\b(references?|bibliograph|cited|citation|citing)\b", re.I)


def wants_bibliography(question: str) -> bool:
    return bool(_ASKS_ABOUT_REFS.search(question))


def bibliography_index(parsed: dict, max_entries: int = 150,
                       width: int = 130) -> str:
    """Compact numbered index of the whole reference list.

    Ordinal resolution alone only covers questions that name a position ("the
    24th reference"). Others quantify over the list — "the index of the LAST
    reference", "how many references include <author>" — which needs the list
    itself, and the answer's `citation_id` is the printed number. Handing over
    the parsed index makes both a lookup rather than a reading exercise.
    """
    entries = reference_entries(parsed)
    if not entries:
        return ""
    shown = entries[:max_entries]
    lines = [f"  [{e['n']}] (page {e['page']}) {e['text'][:width]}"
             for e in shown]
    head = (f"Reference list parsed from this paper ({len(entries)} entries, "
            f"numbered as printed; the last is [{entries[-1]['n']}])")
    if len(shown) < len(entries):
        lines.append(f"  ... {len(entries) - len(shown)} further entries not shown")
    return head + ":\n" + "\n".join(lines)


# ---------------------------------------------------------- page selection

def _bm25_pages(question: str, parsed: dict, n: int) -> set[int]:
    from rank_bm25 import BM25Okapi
    pages = parsed["pages"]
    tok = [_TOKEN.findall(pg["text"].lower()) or ["empty"] for pg in pages]
    scores = BM25Okapi(tok).get_scores(_TOKEN.findall(question.lower()))
    order = sorted(range(len(pages)), key=lambda i: -scores[i])[:n]
    return {pages[i]["page"] for i in order}


def select_pages(question: str, parsed: dict, cap: int = PAGE_CAP) -> list[dict]:
    """Pages to show the evidence call, always in document order.

    Whole paper when it fits under `cap` (100% gold-page recall measured). Over
    the cap, fall back to BM25 top-8 unioned with the anchors — 75.8% measured,
    versus 52.6% for the old top-4-only policy.
    """
    pages = parsed["pages"]
    if len(pages) <= cap:
        return pages
    keep = _bm25_pages(question, parsed, 8) | anchor_pages(question, parsed)
    return [pg for pg in pages if pg["page"] in keep]

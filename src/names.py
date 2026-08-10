"""Method-name -> paper matching via verbatim and title-initials evidence.

Acronyms like TCM/IMM often appear only in a paper's full text (its self-name),
but match the title's word initials. Tiers:
  0  name appears verbatim in the normalized title
  1  name appears verbatim in the abstract
  2  name's letters are an in-order subsequence of the title-word initials
  3  name's letters are a multiset subset of the title-word initials
Within a tier, candidates are ranked by BM25 score of context text (the
component's concatenated questions) so loose initials matches need topical fit.
"""
import re

_STOP = {"a", "an", "the", "of", "for", "with", "via", "and", "in", "on", "to",
         "by", "is", "are", "as", "at", "from", "towards", "toward"}


def canon(name: str) -> str:
    """Normalize a method name for matching: strip separators, ² -> 2, upper."""
    return re.sub(r"[^A-Z0-9]", "", name.replace("²", "2").upper())


def sub_names(name: str) -> list[str]:
    """Split compound names: 'DEIM-D-FINE-X' -> ['DEIM', 'D-FINE', ...] by
    emitting all contiguous hyphen-part runs with >= 2 letters total."""
    parts = [p for p in name.replace("²", "2").split("-") if p]
    out = set()
    for i in range(len(parts)):
        for j in range(i, len(parts)):
            cand = "-".join(parts[i:j + 1])
            if len(re.sub(r"[^A-Za-z]", "", cand)) >= 2:
                out.add(cand)
    return sorted(out, key=len, reverse=True)


def title_initials(title_norm: str, keep_stopwords: bool = False) -> str:
    words = re.findall(r"[A-Za-z][\w-]*", title_norm)
    return "".join(w[0].upper() for w in words
                   if keep_stopwords or w.lower() not in _STOP)


def _is_subseq(needle: str, hay: str) -> bool:
    it = iter(hay)
    return all(c in it for c in needle)


def _canon_words(title_norm: str) -> tuple[str, set[int], set[int]]:
    """Canonical title plus the offsets where words begin and end, so a
    substring hit can be required to align to whole words: canon() strips all
    separators, so a bare `in` test matches across word boundaries and inside
    longer words ('MoD' inside 'MODel', 'ATT' inside 'mATTer')."""
    words = re.findall(r"[A-Z0-9]+", title_norm.replace("²", "2").upper())
    starts, ends, pos = set(), set(), 0
    for w in words:
        starts.add(pos)
        pos += len(w)
        ends.add(pos)
    return "".join(words), starts, ends


def match_tier(name: str, paper: dict) -> int | None:
    """Best (lowest) matching tier of name against a pool paper, else None."""
    c = canon(name)
    if len(c) < 2:
        return None
    title_c, w_start, w_end = _canon_words(paper["title_norm"])
    i = title_c.find(c)
    while i != -1:
        end = i + len(c)
        # word-aligned, tolerating a plural: 'Transformer' should still
        # tier-0 match a title word 'Transformers'
        if i in w_start and (end in w_end or
                             (end + 1 in w_end and title_c[end] == "S")):
            return 0
        i = title_c.find(c, i + 1)
    # verbatim in abstract as a standalone-ish token. Acronyms carry case
    # ('MoST' the method vs 'most' the word, 2762 abstracts), so fold case
    # only for descriptive names, which have no such collision.
    pat = re.escape(name.replace("²", "2"))
    acronymish = sum(ch.isupper() for ch in name) >= 2
    if re.search(rf"(?<![A-Za-z0-9]){pat}(?![A-Za-z0-9])",
                 paper.get("abstract") or "",
                 0 if acronymish else re.IGNORECASE):
        return 1
    letters = re.sub(r"[^A-Z]", "", c)
    if len(letters) >= 3:
        # try initials both with and without stopwords: 'MoD' needs the 'of'.
        # All tier-2 (in-order) checks run before any tier-3 (anagram) check so
        # a subsequence match is never underweighted (audit M7).
        variants = [title_initials(paper["title_norm"], ks) for ks in (False, True)]
        for initials in variants:
            if _is_subseq(letters, initials):
                return 2
        for initials in variants:
            pool = list(initials)
            if all(ch in pool and not pool.remove(ch) for ch in letters):
                return 3
    return None


TIER_WEIGHT = {0: 3.0, 1: 2.5, 2: 1.5, 3: 0.75}


def name_candidates(name: str, papers: list[dict], context_scores: dict[str, float],
                    top_n: int = 3, ctx_lambda: float = 2.0) -> list[tuple[str, float]]:
    """Score pool papers for a method name by combined match-tier + context
    evidence. A loose initials match with strong topical context must be able to
    beat a verbatim-abstract match with none (acronym collisions: TCM = both
    'Truncated Consistency Models' and Traditional Chinese Medicine).
    context_scores: {paper_id: bm25 score of the surrounding question context}.
    Returns [(paper_id, score)]."""
    max_ctx = max(context_scores.values(), default=0.0) or 1.0
    scored = []
    for p in papers:
        tier = match_tier(name, p)
        if tier is None:
            continue
        ctx = context_scores.get(p["paper_id"], 0.0) / max_ctx
        scored.append((p["paper_id"], TIER_WEIGHT[tier] + ctx_lambda * ctx))
    scored.sort(key=lambda x: -x[1])
    return scored[:top_n]

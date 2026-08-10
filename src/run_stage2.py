"""Stage 2: evidence grounding + answers on top of stage-1c paper predictions.

Call A (per question x predicted parsed paper): LLM sees the paper's
table/figure index + question-relevant pages, returns evidence locators and
extracted facts (with verbatim quotes).
Call B (per question): LLM synthesizes the final answer from all extracted
facts, conditioned on answer_types (MC options / table schema).

Papers without a local parsed PDF are skipped (their evidence is not emitted).

Defaults to the dev split. For the released test set:
    python src/run_stage2.py --inputs data/data/test.jsonl --tag test
which reads runs/stage1c_test.jsonl, writes runs/stage2_test.jsonl (the
submission file) and skips scoring, since no gold ships with the test set.
"""
import argparse
import html
import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import config
import corpus
import llm
import pages
import tables

PARSED = config.CACHE / "parsed"


def load_parsed(pid):
    path = PARSED / f"{pid}.json"
    return json.loads(path.read_text()) if path.exists() else None


def load_parsed_alt(pid):
    path = config.CACHE / "parsed_alt" / f"{pid}.json"
    return json.loads(path.read_text()) if path.exists() else None


def mc_options(inp: dict) -> list[tuple[str, str]]:
    """Multiple-choice options as [(label, text)].

    The 2026-08-04 challenge release changed this field from a {label: text}
    dict to a list of {label, text} objects, and warns that the option count is
    not always four (test_extra has 5-option rows). Accept both shapes.
    """
    opts = inp.get("multiple_choice_options")
    if isinstance(opts, dict):
        return [(str(k), str(v)) for k, v in opts.items()]
    out = []
    for o in opts or []:
        if isinstance(o, dict) and o.get("label") is not None:
            out.append((str(o["label"]), str(o.get("text", ""))))
    return out


def render_options(inp: dict) -> str:
    rows = mc_options(inp)
    if not rows:
        return "  (none given)"
    return "\n".join(f"  {label}) {text}" for label, text in rows)


def permute_inp(inp: dict, order: list[int]) -> dict:
    """Copy of `inp` whose option TEXTS are re-assigned to the label slots in
    `order`: slot i keeps its original label but shows the text of option
    order[i]. Label alphabet is unchanged, so the model's answer format is
    unaffected."""
    opts = mc_options(inp)
    labels = [l for l, _ in opts]
    permuted = [{"label": labels[i], "text": opts[order[i]][1]}
                for i in range(len(opts))]
    return dict(inp, multiple_choice_options=permuted)


def unpermute_label(label: str, inp: dict, order: list[int]) -> str | None:
    """Map an answer given on the permuted view back to the original label."""
    labels = [l for l, _ in mc_options(inp)]
    up = {l.upper(): i for i, l in enumerate(labels)}
    i = up.get(str(label or "").strip().upper())
    return labels[order[i]] if i is not None and i < len(order) else None


def _permutations(n: int) -> list[list[int]]:
    """Identity, reversal, and a rotation — three views of the same options.
    Enough to detect order sensitivity and break a tie without a full n! sweep."""
    ident = list(range(n))
    return [ident, ident[::-1], ident[1:] + ident[:1]]


def debias_mc(inp: dict, answer: dict, prompt_for, qid: str) -> tuple[str, dict]:
    """Resolve the multiple-choice answer by majority vote over option orders.

    Motivation: on the challenge test split our answers concentrated on the last
    presented option (A 8 / B 8 / C 12 / D 22 of 50) while a competing system
    scored 50/50, and the distribution did not move when upstream paper
    predictions changed — i.e. the skew lives in answer synthesis, not
    retrieval. Re-asking with the option texts moved between label slots
    separates a genuine preference from a positional one.

    `prompt_for(inp_variant)` must build the full answer prompt for a variant.
    Returns (label, diagnostics). Falls back to the original answer on any error.
    """
    base = str(answer.get("multiple_choice", {}).get("gold") or "").strip().upper()
    opts = mc_options(inp)
    if len(opts) < 2:
        return base, {}
    votes = [base]
    for k, order in enumerate(_permutations(len(opts))[1:], start=1):
        try:
            res = llm.ask_json(prompt_for(permute_inp(inp, order)),
                               tag=f"mcperm{k}_{qid}")
            got = res.get("multiple_choice", {})
            got = got.get("gold") if isinstance(got, dict) else None
            mapped = unpermute_label(got, inp, order)
            if mapped:
                votes.append(mapped.upper())
        except Exception as e:
            print(f"  LLM fail mcperm{k} {qid}: {e}", file=sys.stderr)
    tally = Counter(votes)
    winner, n = tally.most_common(1)[0]
    # a plurality of one over a 3-way split is not evidence; keep the original
    if n == 1:
        winner = base
    return winner, {"votes": votes, "agreed": n, "changed": winner != base}


_SUBFIG = re.compile(r"^((?:Table|Figure)\s+\d+)[a-z]$", re.IGNORECASE)


def validate_evidence(evidence: list[dict]) -> list[dict]:
    """Nothing upstream stops the LLM from emitting a fabricated locator, so
    check every entry against the parsed paper before it can reach the
    submission: a cited table/figure id must exist in the parse (its page is
    then snapped to where the object actually is), and a bare page must be an
    int within the paper's page range. Emitted ids drop trailing subfigure
    letters (gold only ever uses parent-level 'Figure N') AFTER the page snap,
    so the subfigure's own page is kept."""
    out = []
    for ev in evidence:
        parsed = load_parsed(ev["paper_id"])
        if not parsed:
            continue
        loc = ev.get("locator", {})
        try:
            page = int(loc.get("page"))
        except (TypeError, ValueError):
            page = None
        # only a table/figure citation is *about* the object; a text_span may
        # carry an incidental object id because the prose discusses it, and
        # snapping such a page to the caption would relocate correct evidence
        obj_id = (loc.get("table_id") or loc.get("figure_id")
                  if ev.get("source_type") in ("table", "figure") else None)
        if obj_id:
            # object lookup first: it supplies the page even when the LLM's
            # page field is missing or malformed
            obj = next((o for o in parsed["objects"]
                        if o["id"].lower() == str(obj_id).lower()), None)
            if obj is None:
                print(f"  dropped evidence (no such object): {ev}",
                      file=sys.stderr)
                continue
            page = obj["page"]
            for k in ("table_id", "figure_id"):
                if loc.get(k):
                    loc[k] = _SUBFIG.sub(r"\1", str(loc[k]))
        else:
            n_pages = max((p["page"] for p in parsed.get("pages") or []),
                          default=0)
            if page is None or not 1 <= page <= n_pages:
                print(f"  dropped evidence (bad/out-of-range page "
                      f"{loc.get('page')!r}): {ev}", file=sys.stderr)
                continue
            # The 2026-08-04 evaluator keys equation_algorithm on
            # equation_id/algorithm_id and citation_context on citation_id.
            # Every dev gold entry of those types carries one, so an entry
            # without one cannot match and only costs precision. (format.md
            # allows citation_context "page and/or citation_id", so this is a
            # dev-supported bet, not a certainty — measured, see AUDIT round 8.)
            st = ev.get("source_type")
            if st == "equation_algorithm" and not (loc.get("equation_id")
                                                   or loc.get("algorithm_id")):
                print(f"  dropped {st} without equation/algorithm id: {ev}",
                      file=sys.stderr)
                continue
            if st == "citation_context" and loc.get("citation_id") is None:
                print(f"  dropped {st} without citation_id: {ev}",
                      file=sys.stderr)
                continue
        loc["page"] = page
        out.append(ev)
    return out


_LEGAL_SOURCE_TYPES = ("table", "figure", "text_span", "equation_algorithm",
                       "citation_context")


def check_submission(lines: list[str], inputs: list[dict],
                     pool_ids: set) -> list[str]:
    """Report-only structural check of the emitted submission against
    data/docs/format.md. On a test run the evaluator never executes (there is
    no gold), so this is the ONLY thing standing between a malformed file and
    the leaderboard. Never mutates: it reports, the operator decides."""
    problems = []
    by_id = {i["query_id"]: i for i in inputs}
    seen = set()
    for n, line in enumerate(lines, start=1):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            problems.append(f"line {n}: not valid JSON ({e})")
            continue
        qid = rec.get("query_id")
        if qid not in by_id:
            problems.append(f"line {n}: query_id {qid!r} is not in the inputs")
            continue
        seen.add(qid)
        inp = by_id[qid]
        for p in rec.get("gold_papers") or []:
            pid = p.get("paper_id") if isinstance(p, dict) else None
            if pid not in pool_ids:
                problems.append(f"{qid}: paper_id {pid!r} is not in the pool")
        for ev in rec.get("evidence") or []:
            st = ev.get("source_type")
            loc = ev.get("locator") or {}
            if st not in _LEGAL_SOURCE_TYPES:
                problems.append(f"{qid}: illegal source_type {st!r}")
            if not isinstance(loc.get("page"), int):
                problems.append(f"{qid}: page {loc.get('page')!r} is not an int")
            if st == "table" and not loc.get("table_id"):
                problems.append(f"{qid}: table evidence without table_id")
            if st == "figure" and not loc.get("figure_id"):
                problems.append(f"{qid}: figure evidence without figure_id")
            # scored object ids as of 2026-08-04; page alone never matches gold
            if st == "equation_algorithm" and not (loc.get("equation_id")
                                                   or loc.get("algorithm_id")):
                problems.append(f"{qid}: equation_algorithm evidence without "
                                "equation_id/algorithm_id")
            if st == "citation_context" and loc.get("citation_id") is None:
                problems.append(f"{qid}: citation_context evidence without "
                                "citation_id")
        answer = rec.get("answer") or {}
        for want in inp.get("answer_types", []):
            if want not in answer:
                problems.append(f"{qid}: answer_types wants {want!r}, absent")
        for extra in set(answer) - set(inp.get("answer_types", [])):
            problems.append(f"{qid}: answer has unrequested component {extra!r}")
        if "multiple_choice" in answer:
            labels = {l for l, _ in mc_options(inp)}
            got = str(answer["multiple_choice"].get("gold") or "").strip()
            if labels and got.upper() not in {l.upper() for l in labels}:
                problems.append(f"{qid}: multiple_choice gold {got!r} is not "
                                f"one of this row's labels {sorted(labels)}")
        if "table" in answer:
            cols = {str(c.get("name")) for c in inp.get("table_schema", [])}
            for row in answer["table"].get("rows") or []:
                for bad in set(row) - cols:
                    problems.append(f"{qid}: table row has non-schema column "
                                    f"{bad!r}")
    for qid in by_id:
        if qid not in seen:
            problems.append(f"{qid}: no line emitted for this question")
    return problems


def enrich_locators(evidence: list[dict], question: str) -> None:
    """Fill equation_id / citation_id from the question when it states them.

    Both are scored object ids as of the 2026-08-04 evaluator. When the question
    says "equation 6" or "the 24th reference" that number is not a judgement
    call, so it overrides whatever the model reported. Mutates in place.
    """
    eq = re.findall(r"\b(?:equation|eq\.?)\s*\(?(\d+)\)?", question, re.I)
    cite = pages.reference_ordinal(question)
    for ev in evidence:
        loc = ev.get("locator")
        if not isinstance(loc, dict):
            continue
        if ev.get("source_type") == "equation_algorithm" and len(eq) == 1:
            loc["equation_id"] = f"Equation {eq[0]}"
        if ev.get("source_type") == "citation_context" and cite is not None:
            loc["citation_id"] = cite


def _fit_json(content, budget: int) -> str:
    """Serialize within budget WITHOUT slicing mid-JSON: a raw [:2500] cut a
    table transcript mid-structure and discarded the tail rows the answer
    needed. Shrink the dominant collection (table rows, or a figure's
    printed_values) with an explicit omission marker instead; the raw slice
    survives only as a last resort for pathological shapes."""
    s = json.dumps(content, ensure_ascii=False)
    if len(s) <= budget:
        return s
    if isinstance(content, dict):
        rows = content.get("rows")
        if isinstance(rows, list) and len(rows) > 1:
            for n in range(len(rows) - 1, 0, -1):
                kept = dict(content, rows=rows[:n],
                            rows_omitted=f"{len(rows) - n} more rows not shown")
                s = json.dumps(kept, ensure_ascii=False)
                if len(s) <= budget:
                    return s
        vals = content.get("printed_values")
        if isinstance(vals, dict) and len(vals) > 1:
            items = list(vals.items())
            for n in range(len(items) - 1, 0, -1):
                kept = dict(content, printed_values=dict(items[:n]))
                kept["values_omitted"] = f"{len(items) - n} more not shown"
                s = json.dumps(kept, ensure_ascii=False)
                if len(s) <= budget:
                    return s
    return s[:budget]


_TOKEN = re.compile(r"\w+")


def relevant_pages(question: str, parsed: dict, n: int = 4) -> list[dict]:
    """SUPERSEDED by pages.select_pages — retained only as the baseline that
    research/pageselect_experiment.py measures against (52.6% gold-page recall).

    Rank the paper's pages against the question with a per-paper BM25."""
    from rank_bm25 import BM25Okapi
    pages = parsed["pages"]
    if len(pages) <= n:
        return pages
    tokenized = [_TOKEN.findall(pg["text"].lower()) for pg in pages]
    bm25 = BM25Okapi([t or ["empty"] for t in tokenized])
    scores = bm25.get_scores(_TOKEN.findall(question.lower()))
    order = sorted(range(len(pages)), key=lambda i: -scores[i])[:n]
    return [pages[i] for i in sorted(order)]  # keep document order


def evidence_prompt(question: str, parsed: dict, meta: dict) -> str:
    obj_index = "\n".join(
        f"  {o['id']} (page {o['page']}): {o['caption'][:150]}"
        for o in parsed["objects"]) or "  (none detected)"
    sel = pages.select_pages(question, parsed)
    whole = len(sel) == len(parsed["pages"])
    page_text = "\n\n".join(
        f"--- page {pg['page']} ---\n{pg['text'][:pages.PAGE_CHARS]}"
        for pg in sel)
    # A question that addresses a reference by ordinal ("the 24th reference")
    # shares no vocabulary with the page holding it, so resolve the bibliography
    # deterministically and hand over the exact entry instead.
    ref = pages.resolve_reference(question, parsed)
    ref_block = ""
    if ref:
        ref_block = (
            "\nThis question addresses a reference by its position. The entry "
            "below was extracted deterministically from this paper's own "
            "reference list — treat it as authoritative over anything you infer "
            "from the page text, cite its page as `citation_context` with "
            f"citation_id {ref['n']}, and include its text verbatim as a "
            f"fact:\n  [{ref['n']}] (page {ref['page']}) {ref['text']}\n")
    elif pages.wants_bibliography(question):
        # questions that quantify over the reference list rather than index it
        idx = pages.bibliography_index(parsed)
        if idx:
            ref_block = ("\nThis question concerns the paper's references. " + idx
                         + "\nUse the printed number as `citation_id`.\n")
    return (
        "You are locating evidence in a research paper to answer a question.\n\n"
        f"Question: {question}\n\n"
        f"Paper: {meta['title_norm']} ({meta['venue']} {meta['year']}, "
        f"{parsed['n_pages']} pages)\n\n"
        f"Tables/Figures index:\n{obj_index}\n"
        f"{ref_block}\n"
        + ("Full text of the paper, page by page:\n" if whole else
           "Selected pages:\n") + page_text + "\n\n"
        "Identify the evidence locations that contain the answer. source_type is "
        "one of: table, figure, text_span, equation_algorithm, citation_context. "
        "Pick it by what the question TARGETS, because the label is scored: a "
        "numbered equation or a named algorithm -> equation_algorithm; a "
        "bibliography entry or a cited work -> citation_context; a table or a "
        "figure -> table/figure; only otherwise -> text_span. "
        "For table/figure use the index above for the correct page and id. "
        "Extract the answer-relevant facts as short strings with exact values "
        "and a verbatim quote. If this paper does not contain relevant evidence, "
        "return empty lists.\n"
        'Return {"evidence": [{"source_type": "...", "page": <int>, '
        '"table_id": "Table N" (tables only), "figure_id": "Figure N" (figures '
        'only), "equation_id": "Equation N" (equation_algorithm only — use the '
        'number as printed next to the equation, or "Equation 0" if the '
        'equation carries no printed number), "citation_id": <the reference\'s '
        'printed number, citation_context only>}], '
        '"facts": ["<fact with value and short quote>", ...]}')


def answer_prompt(inp: dict, facts_by_paper: dict[str, list], meta_by_id: dict,
                  transcripts: list | None = None,
                  evidence_pages: list | None = None) -> str:
    transcripts = transcripts or []
    evidence_pages = evidence_pages or []
    parts = [f"Question: {inp['question']}\n"]
    if evidence_pages:
        parts.append("Source text of the evidence pages:")
        for pid, page, text in evidence_pages:
            parts.append(f"[{meta_by_id[pid]['title_norm'][:60]} p{page}]\n"
                         f"{text[:1200]}")
    verified_t = [(p, t) for p, t in transcripts if t["verified"] >= 0.8]
    unverified_t = [(p, t) for p, t in transcripts if t["verified"] < 0.8]
    if verified_t:
        parts.append("Transcriptions of the cited tables/figures whose numbers "
                     "were verified against the page text (authoritative — "
                     "prefer these values over the facts below). "
                     "Camera-ready and preprint versions may number tables "
                     "differently: when two versions of the same-numbered object "
                     "appear, use the one whose CONTENT matches what the "
                     "question describes:")
        for pid, t in verified_t:
            title = meta_by_id[pid]["title_norm"][:60]
            parts.append(f"[{title}] {t['id']} (page {t['page']}, "
                         f"numeric verification {t['verified']}):\n"
                         + _fit_json(t["content"], 4000))
    if unverified_t:
        parts.append("UNVERIFIED transcriptions (their numbers could NOT be "
                     "confirmed against the page's text layer — often a "
                     "raster-image page, but possibly misread values; trust "
                     "the verified transcriptions, source page text, and "
                     "extracted facts over these when they conflict):")
        for pid, t in unverified_t:
            title = meta_by_id[pid]["title_norm"][:60]
            parts.append(f"[{title}] {t['id']} (page {t['page']}, "
                         f"numeric verification {t['verified']}):\n"
                         + _fit_json(t["content"], 4000))
    parts.append("Facts extracted from the relevant papers:")
    for pid, facts in facts_by_paper.items():
        title = meta_by_id[pid]["title_norm"][:80]
        for f in facts:
            parts.append(f"- [{title}] {f}")
    if not any(facts_by_paper.values()):
        parts.append("- (no facts extracted; answer from the question context only)")
    types = inp.get("answer_types", [])
    spec = []
    if "multiple_choice" in types:
        labels = [l for l, _ in mc_options(inp)]
        parts.append("Multiple-choice options:\n" + render_options(inp))
        spec.append('"multiple_choice": {"gold": "<label>"} — answer with '
                    f"EXACTLY one of these labels: {', '.join(labels)}")
    if "freeform" in types:
        spec.append('"freeform": {"text": "<the SHORTEST sufficient answer: '
                    'bare number/phrase if the question asks for a value; no '
                    'units, no parentheticals, no extra qualifying words>"}')
    if "table" in types:
        schema = inp.get("table_schema", [])
        cols = []
        for c in schema:
            role = "ROW KEY" if c.get("is_row_key") else str(c.get("type", "string"))
            cols.append(f'"{c.get("name")}" ({role})')
        spec.append('"table": {"rows": [{...}]} — one object per row, using '
                    f"EXACTLY these column names: {', '.join(cols)}")
        parts.append(
            "Table rules: for row keys use the SHORT method/entity name as the "
            "question writes it — no '(ours)', no citations, no '+' prefixes, no "
            "extra qualifiers. Only when a row is a condition/variant with no "
            "name in the question (an ablation or oracle setting) use the "
            "table's own row label verbatim. When a row key is a paper title, "
            "copy the title EXACTLY as it appears in the bracketed paper name "
            "above — do not re-type or fix its punctuation. String cells: "
            "copy the value exactly as printed, "
            "including any '±' part, but drop citation markers. Cells in "
            "number-typed columns must be bare JSON numbers. If the table "
            "prints a dash ('-', '--') for a cell, output the string '-' as "
            "printed. Include one row "
            "for every entity the question asks about; null only if the "
            "row/column combination is truly absent from the table.")
    parts.append("\nProvide the answer in this JSON shape:\n{" + ", ".join(spec) + "}")
    parts.append("Be precise: multiple-choice distractors are often adjacent "
                 "table cells, so match the exact condition asked.")
    return "\n".join(parts)


_DECOR = re.compile(r"\s*(\[\d+\]|\((?:ours|Ours)\)|[†‡*])\s*")


def _clean_cell(v, is_row_key=False):
    if not isinstance(v, str):
        return v
    v = _DECOR.sub(" ", v)
    v = re.sub(r"\s+", " ", v).strip()
    if is_row_key:  # '+ Method' prefixes only appear in row labels; a value
        v = v.lstrip("+ ").strip()  # cell like '+1.2' must keep its sign
    return v


def _conform_rows(rows, schema) -> list[dict]:
    """Force predicted rows onto the exact schema columns: keep schema keys,
    map a stray key onto the single missing schema column if unambiguous, and
    strip decoration markers from string values."""
    if not isinstance(rows, list) or not schema:
        return rows if isinstance(rows, list) else []
    names = [str(c.get("name")) for c in schema]
    row_keys = {str(c.get("name")) for c in schema if c.get("is_row_key")}
    out = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        kept = {k: _clean_cell(v, is_row_key=k in row_keys)
                for k, v in row.items() if k in names}
        missing = [n for n in names if n not in kept]
        stray = [k for k in row if k not in names]
        if len(missing) == 1 and len(stray) == 1:
            kept[missing[0]] = _clean_cell(row[stray[0]],
                                           is_row_key=missing[0] in row_keys)
        out.append(kept)
    return out


def evidence_source_text(evidence: list[dict], max_pages: int = 3,
                         budget: int = 3000) -> list[tuple]:
    """The raw parsed page text behind each cited locator, deduped by
    (paper, page).

    This is deliberately the ONLY input the entailment gate gets. The existing
    verify pass re-reads the pipeline's own transcripts and facts, so it can
    only detect self-inconsistency — it cannot tell whether a claim came from
    the document or from the model's pretrained knowledge of these papers. A
    grounding check has to compare against the document itself.
    """
    out, seen = [], set()
    for ev in evidence:
        pid, page = ev["paper_id"], (ev.get("locator") or {}).get("page")
        if (pid, page) in seen or page is None:
            continue
        parsed = load_parsed(pid)
        if not parsed:
            continue
        pg = next((p for p in parsed["pages"] if p["page"] == page), None)
        if not pg:
            continue
        seen.add((pid, page))
        out.append((pid, page, pg["text"][:budget]))
        if len(out) >= max_pages:
            break
    return out


def entailment_prompt(inp: dict, answer: dict, sources: list[tuple],
                      meta_by_id: dict) -> str:
    parts = [
        "You are auditing whether an answer is SUPPORTED BY THE SOURCE TEXT "
        "below, and nothing else. You may know these papers from elsewhere — "
        "ignore that entirely. If a claim is true but the source text below "
        "does not state it, it is NOT supported.",
        f"\nQuestion: {inp['question']}",
        f"\nProposed answer: {json.dumps(answer)}",
    ]
    if inp.get("multiple_choice_options"):
        parts.append("MC options:\n" + render_options(inp))
    if sources:
        parts.append("\nSource text, extracted verbatim from the cited pages of "
                     "the cited papers:")
        for pid, page, text in sources:
            parts.append(f"--- [{meta_by_id[pid]['title_norm'][:60]}] page "
                         f"{page} ---\n{text}")
        parts.append(
            "\nNote: this text is machine-extracted, so TABLE cells often "
            "appear in scrambled order. For a value taken from a table, judge "
            "whether the value is PRESENT on the page, not whether the layout "
            "reads correctly.")
    else:
        parts.append("\nSource text: NONE — no evidence was located for this "
                     "question. Nothing can be supported.")
    parts.append(
        '\nReturn {"multiple_choice": {"supported": true/false, "quote": '
        '"<verbatim span from the source that supports it, or empty>"}, '
        '"freeform": {"supported": true/false, "quote": "..."}} — include a key '
        "ONLY for a component present in the proposed answer. Judge strictly.")
    return "\n".join(parts)


# Components the gate governs. `table` is deliberately excluded: numeric table
# cells already get a mechanical grounding check (tables._verify compares every
# emitted number against the page's raw character set), which beats asking a
# model to adjudicate a scrambled text layer. MC and freeform had no grounding
# check at all — that is the gap this closes.
_GATED = ("multiple_choice", "freeform")


def entailment_gate(inp: dict, answer: dict, evidence: list[dict],
                    meta_by_id: dict, mode: str) -> tuple[dict, dict]:
    """Audit each gated answer component against its own cited source text.

    mode 'report'  -> record verdicts, never change the answer.
    mode 'enforce' -> additionally withdraw unsupported components: an
                      unsupported claim is replaced by NO claim, so the
                      submission never asserts what its evidence cannot back.
    Returns (answer, verdicts). Fails OPEN: a gate error must never cost an
    answer that the pipeline already computed.
    """
    qid = inp["query_id"]
    present = [k for k in _GATED if isinstance(answer.get(k), dict)]
    if mode == "off" or not present:
        return answer, {}
    sources = evidence_source_text(evidence)
    try:
        res = llm.ask_json(
            entailment_prompt(inp, {k: answer[k] for k in present}, sources,
                              meta_by_id),
            tag=f"entail_{qid}")
    except Exception as e:
        print(f"  LLM fail entail {qid}: {e}", file=sys.stderr)
        return answer, {"error": repr(e)}

    verdicts = {"sources": [f"{p}:p{pg}" for p, pg, _ in sources]}
    for key in present:
        v = res.get(key)
        v = v if isinstance(v, dict) else {}
        supported = v.get("supported") is True or \
            str(v.get("supported")).lower() == "true"
        verdicts[key] = {"supported": supported,
                         "quote": str(v.get("quote") or "")[:300]}
        if supported or mode != "enforce":
            continue
        # withdraw the claim but keep the schema key: the submission format
        # wants a component for every requested answer_type, and an empty
        # component asserts nothing rather than asserting something unbacked.
        answer[key] = {"gold": ""} if key == "multiple_choice" else {"text": ""}
        verdicts[key]["withdrawn"] = True
        print(f"  entailment: withdrew {key} for {qid} "
              f"(no support in {len(sources)} cited page(s))", file=sys.stderr)
    return answer, verdicts


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="LitTraceQA stage 2: evidence grounding + answers")
    ap.add_argument("--inputs", default=None,
                    help="question inputs JSONL (default: dev validation_inputs)")
    ap.add_argument("--gold", default=None,
                    help="gold JSONL for scoring (default: dev validation); "
                         "scoring is skipped when it is absent or does not "
                         "cover the inputs")
    ap.add_argument("--tag", default="",
                    help="output-name suffix, e.g. --tag test reads "
                         "runs/stage1c_test.jsonl and writes runs/stage2_test.jsonl")
    ap.add_argument("--papers", default=None,
                    help="stage-1c predictions JSONL (default: derived from --tag)")
    ap.add_argument("--mc-debias", choices=("off", "permute"), default="off",
                    help="resolve multiple-choice by majority vote over option "
                         "orders, to counter positional bias (2 extra LLM "
                         "calls per MC question)")
    ap.add_argument("--entailment", choices=("off", "report", "enforce"),
                    default="report",
                    help="pre-emit entailment gate: 'report' records whether "
                         "each answer component is supported by its own cited "
                         "source text (answers unchanged); 'enforce' also "
                         "withdraws unsupported components. Verdicts go to "
                         "runs/history/<stage>_<utc>_<sha>.entailment.json")
    return ap.parse_args(argv)


def main(args=None):
    args = args or parse_args()
    stage = "stage2" + (f"_{args.tag}" if args.tag else "")
    import runlog
    runlog.single_instance(stage)
    papers = corpus.load_pool()
    meta_by_id = {p["paper_id"]: p for p in papers}
    # gold table row keys that are paper titles carry the pool's exact bytes,
    # HTML entities included (Don&#x27;t...); the LLM helpfully decodes them,
    # and the evaluator does not — canonicalize back to the pool string
    title_raw = {}
    for p in papers:
        for t in (p.get("title") or "", p["title_norm"]):
            if t:
                title_raw[html.unescape(t).strip().lower()] = p.get("title") or t
    inputs, _gold = corpus.load_questions(args.inputs, args.gold)
    # Reduce gold to a single boolean and drop the records immediately: nothing
    # in this stage may reach an answer, and the audit checks that property.
    have_gold = bool(_gold)
    del _gold

    papers_path = (config.RUNS / f"stage1c{f'_{args.tag}' if args.tag else ''}.jsonl"
                   if args.papers is None else config.ROOT / args.papers)
    preds = {}
    for line in papers_path.open():
        r = json.loads(line)
        preds[r["query_id"]] = [p["paper_id"] for p in r["gold_papers"]]
    missing = [i["query_id"] for i in inputs if i["query_id"] not in preds]
    if missing:  # a stale/torn stage1c file must fail loudly, not emit blanks
        sys.exit(f"{papers_path.name} is missing {len(missing)} query_ids "
                 f"(e.g. {missing[:5]}) — re-run stage 1c first")

    scan_path = config.CACHE / "scan_results.json"
    scan_results = json.loads(scan_path.read_text()) if scan_path.exists() else {}

    def solve(inp):
        # one bad question must not kill the whole run: ex.map re-raises on
        # iteration and every other result would be lost with it
        try:
            qid, evidence, answer = _solve(inp)
        except Exception as e:
            print(f"  FATAL solve {inp['query_id']}: {e!r} — emitting empty",
                  file=sys.stderr)
            return inp["query_id"], [], {}, {}
        # validation OUTSIDE the guarded region: a validator bug must cost at
        # most the evidence, never the already-computed answer
        try:
            evidence = validate_evidence(evidence)
        except Exception as e:
            print(f"  FATAL validate {qid}: {e!r} — dropping evidence only",
                  file=sys.stderr)
            evidence = []
        # deterministic override: when the QUESTION itself names the equation
        # number or the reference ordinal, that beats the model's reading
        try:
            enrich_locators(evidence, inp["question"])
        except Exception as e:
            print(f"  enrich fail {qid}: {e!r}", file=sys.stderr)
        # entailment gate LAST, on the validated evidence: it must audit exactly
        # the locators that will be submitted, not an earlier superset
        try:
            answer, verdict = entailment_gate(inp, answer, evidence,
                                              meta_by_id, args.entailment)
        except Exception as e:
            print(f"  FATAL entail {qid}: {e!r} — answer left unchanged",
                  file=sys.stderr)
            verdict = {"error": repr(e)}
        return qid, evidence, answer, verdict

    def _solve(inp):
        qid = inp["query_id"]
        evidence, facts_by_paper, transcripts = [], {}, []
        for pid in preds.get(qid, [])[:4]:
            parsed = load_parsed(pid)
            if not parsed:
                continue
            try:
                res = llm.ask_json(evidence_prompt(inp["question"], parsed,
                                                   meta_by_id[pid]),
                                   tag=f"ev_{qid}_{pid}")
            except Exception as e:
                print(f"  LLM fail ev {qid} {pid}: {e}", file=sys.stderr)
                continue
            for ev in res.get("evidence", [])[:3]:
                st = ev.get("source_type")
                if st not in ("table", "figure", "text_span",
                              "equation_algorithm", "citation_context"):
                    continue
                loc = {"page": ev.get("page")}
                if st == "table" and ev.get("table_id"):
                    loc["table_id"] = ev["table_id"]
                if st == "figure" and ev.get("figure_id"):
                    loc["figure_id"] = ev["figure_id"]
                # scored since the 2026-08-04 evaluator update: these two
                # source types now carry an object id in the evidence key, and
                # emitting page alone mismatches every gold entry of that type
                if st == "equation_algorithm" and ev.get("equation_id"):
                    loc["equation_id"] = ev["equation_id"]
                if st == "equation_algorithm" and ev.get("algorithm_id"):
                    loc["algorithm_id"] = ev["algorithm_id"]
                if st == "citation_context" and ev.get("citation_id") is not None:
                    loc["citation_id"] = ev["citation_id"]
                if loc["page"]:
                    evidence.append({"paper_id": pid, "source_type": st,
                                     "locator": loc})
            if res.get("facts"):
                facts_by_paper[pid] = res["facts"][:8]

        # scan questions: the deep full-text pass already located evidence.
        # Merged BEFORE transcription/source-text so scan evidence gets a
        # transcript and page text too, not just a submission line.
        _LEGAL = ("table", "figure", "text_span", "equation_algorithm",
                  "citation_context")
        for ev in scan_results.get(qid, {}).get("evidence", []):
            if ev.get("source_type") in _LEGAL and ev not in evidence:
                evidence.append(ev)

        # VLM-transcribe the cited tables/figures — budgeted per paper so one
        # paper's citations cannot starve the rest on multi-paper questions.
        # Two passes: all main-version transcripts first, then alt (preprint)
        # versions only into leftover budget — alts previously bypassed both
        # caps, letting one paper's main+alt pairs consume every slot.
        per_paper = Counter()
        alt_wanted = []
        for ev in evidence:
            pid = ev["paper_id"]
            if len(transcripts) >= 6 or per_paper[pid] >= 2:
                continue
            obj_id = (ev["locator"].get("table_id")
                      or ev["locator"].get("figure_id"))
            if not obj_id:
                continue
            parsed = load_parsed(pid)
            if not parsed:
                continue
            obj = next((o for o in parsed["objects"]
                        if o["id"].lower() == str(obj_id).lower()), None)
            if obj and not any(t["id"] == obj["id"] and p == pid
                               for p, t in transcripts):
                t = tables.transcribe(pid, obj)
                if t:
                    transcripts.append((pid, t))
                    per_paper[pid] += 1
                    alt_wanted.append((pid, obj))
        # gold/questions reference mixed PDF versions: if the arXiv version
        # has the same-numbered object on a different page, transcribe it too
        # and let answer synthesis pick by content
        for pid, obj in alt_wanted:
            if len(transcripts) >= 8:
                break
            alt_parsed = load_parsed_alt(pid)
            alt_obj = alt_parsed and next(
                (o for o in alt_parsed["objects"]
                 if o["id"].lower() == obj["id"].lower()), None)
            if alt_obj and alt_obj["page"] != obj["page"]:
                ta = tables.transcribe(pid, alt_obj, alt=True)
                if ta:
                    ta = dict(ta, id=f"{ta['id']} (preprint version)")
                    transcripts.append((pid, ta))

        # text of evidence-cited text_span pages: the facts channel can lose
        # the decisive sentence, so give answer synthesis the source directly
        evidence_pages = []
        for ev in evidence:
            if ev["source_type"] != "text_span" or len(evidence_pages) >= 3:
                continue
            parsed = load_parsed(ev["paper_id"])
            if not parsed:
                continue
            pg = next((p for p in parsed["pages"]
                       if p["page"] == ev["locator"]["page"]), None)
            if pg:
                evidence_pages.append((ev["paper_id"], pg["page"], pg["text"]))

        # content rescue: table numbering shifts across paper revisions, so a
        # question-named "Table N" whose transcript lacks the question's
        # distinctive tokens is probably the wrong table — find the table
        # whose PAGE TEXT contains those tokens and transcribe it too
        named = re.findall(r"\b(?:Table|Figure)\s+\d+", inp["question"])
        distinctive = [t for t in re.findall(r"[\w/^.+-]{3,}", inp["question"])
                       if any(c.isdigit() or c in "_^/" for c in t)
                       and not t.replace(".", "").isdigit()]
        if named and transcripts and distinctive:
            blob = json.dumps([t["content"] for _, t in transcripts]).lower()
            if not any(d.lower() in blob for d in distinctive):
                for pid in preds.get(qid, [])[:4]:
                    parsed = load_parsed(pid)
                    if not parsed:
                        continue
                    hot = {pg["page"] for pg in parsed["pages"]
                           if any(d.lower() in pg["text"].lower()
                                  for d in distinctive)}
                    for o in parsed["objects"]:
                        if o["type"] == "table" and o["page"] in hot \
                                and len(transcripts) < 5:
                            t = tables.transcribe(pid, o)
                            if t:
                                t = dict(t, id=f"{t['id']} (content match)")
                                transcripts.append((pid, t))

        answer = {}
        try:
            ans = llm.ask_json(answer_prompt(inp, facts_by_paper, meta_by_id,
                                             transcripts, evidence_pages),
                               tag=f"ans_{qid}")
            for key in ("multiple_choice", "freeform", "table"):
                if key in inp.get("answer_types", []) and isinstance(ans.get(key), dict):
                    answer[key] = ans[key]
            if "table" in answer:
                answer["table"]["rows"] = _conform_rows(
                    answer["table"].get("rows"), inp.get("table_schema", []))
        except Exception as e:
            print(f"  LLM fail ans {qid}: {e}", file=sys.stderr)

        # verification pass (ALCE/AIS-style): re-check the answer against the
        # evidence; correct only on clear contradiction
        if answer:
            vparts = [
                "Verify this answer against the evidence. Change a component "
                "ONLY if the evidence clearly contradicts it AND a "
                "better-supported alternative exists; when in doubt, keep it.",
                f"\nQuestion: {inp['question']}",
                f"Answer types: {inp.get('answer_types')}",
                "MC options:\n" + render_options(inp),
                f"\nCurrent answer: {json.dumps(answer)}",
                "\nEvidence:"]
            for pid, t in transcripts[:4]:
                vparts.append(f"[{meta_by_id[pid]['title_norm'][:50]}] {t['id']}: "
                              + _fit_json(t["content"], 1800))
            for pid, facts in facts_by_paper.items():
                for f in facts[:4]:
                    vparts.append(f"- {f}")
            for pid, page, text in evidence_pages:
                vparts.append(f"[source p{page}] {text[:1000]}")
            vparts.append('\nReturn {"answer": <same-shape answer, corrected or '
                          'unchanged>, "changed": true/false}')
            try:
                v = llm.ask_json("\n".join(vparts), tag=f"verify_{qid}")
                if v.get("changed") and isinstance(v.get("answer"), dict):
                    for key in ("multiple_choice", "freeform", "table"):
                        if key in answer and isinstance(v["answer"].get(key), dict):
                            answer[key] = v["answer"][key]
                    if "table" in answer:
                        answer["table"]["rows"] = _conform_rows(
                            answer["table"].get("rows"), inp.get("table_schema", []))
            except Exception as e:
                print(f"  LLM fail verify {qid}: {e}", file=sys.stderr)

        # option-order debias LAST for multiple choice: it is the targeted fix
        # for the positional skew, so it overrides the verify pass
        if args.mc_debias != "off" and isinstance(
                answer.get("multiple_choice"), dict):
            try:
                label, diag = debias_mc(
                    inp, answer,
                    lambda v: answer_prompt(v, facts_by_paper, meta_by_id,
                                            transcripts, evidence_pages),
                    qid)
                if diag.get("changed"):
                    print(f"  mc-debias {qid}: "
                          f"{answer['multiple_choice'].get('gold')} -> {label} "
                          f"(votes {diag['votes']})", file=sys.stderr)
                answer["multiple_choice"] = dict(answer["multiple_choice"],
                                                 gold=label)
            except Exception as e:
                print(f"  FATAL mc-debias {qid}: {e!r} — keeping original",
                      file=sys.stderr)

        if "table" in answer:
            row_keys = [c["name"] for c in inp.get("table_schema", [])
                        if c.get("is_row_key")]
            for row in answer["table"].get("rows") or []:
                for k in row_keys:
                    v = row.get(k)
                    if isinstance(v, str):
                        raw = title_raw.get(html.unescape(v).strip().lower())
                        if raw:
                            row[k] = raw
        return qid, evidence, answer

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(solve, inputs))

    import runlog
    path = config.RUNS / f"{stage}.jsonl"
    _versioned = runlog.version_stamp(stage)
    lines = [json.dumps({
        "query_id": qid,
        "gold_papers": [{"paper_id": p} for p in preds.get(qid, [])],
        "evidence": evidence, "answer": answer}) + "\n"
        for qid, evidence, answer, _v in results]
    runlog.atomic_write(path, "".join(lines))

    problems = check_submission(lines, inputs, set(meta_by_id))
    if problems:
        print(f"\nSUBMISSION CHECK: {len(problems)} problem(s)", file=sys.stderr)
        for p in problems[:40]:
            print(f"  {p}", file=sys.stderr)
        if len(problems) > 40:
            print(f"  ... and {len(problems) - 40} more", file=sys.stderr)
    else:
        print(f"submission check: OK ({len(lines)} lines)")

    import shutil
    shutil.copy(path, _versioned)

    if args.entailment != "off":
        verdicts = {qid: v for qid, _e, _a, v in results if v}
        _versioned.with_suffix(".entailment.json").write_text(json.dumps(
            {"mode": args.entailment, "verdicts": verdicts}, indent=1))
        n_sup = Counter()
        for v in verdicts.values():
            for key in _GATED:
                if key in v:
                    n_sup[(key, v[key]["supported"])] += 1
        print(f"\nentailment gate ({args.entailment}):")
        for key in _GATED:
            ok, bad = n_sup[(key, True)], n_sup[(key, False)]
            if ok or bad:
                print(f"  {key}: {ok}/{ok + bad} supported by cited source text")
        withdrawn = sum(1 for v in verdicts.values()
                        for key in _GATED if v.get(key, {}).get("withdrawn"))
        if withdrawn:
            print(f"  withdrew {withdrawn} unsupported component(s)")

    if have_gold:
        # evaluate the immutable versioned copy, not the shared path: a second
        # concurrent run rewriting stage2.jsonl must not leak into OUR metrics
        out = subprocess.run([sys.executable, str(config.EVALUATOR),
                              "--gold", str(args.gold or config.VALIDATION_PATH),
                              "--pred", str(_versioned)],
                             capture_output=True, text=True, check=True)
        report = json.loads(out.stdout)
        print(json.dumps(report["metrics"], indent=1))
        report["provenance"] = {"model": llm.MODEL, "cache_gen": llm.CACHE_GEN,
                                "cli_version": llm.cli_version()}
        _versioned.with_suffix(".metrics.json").write_text(
            json.dumps(report, indent=1))
    else:  # test-set run: this file IS the submission, there is nothing to score
        print(f"wrote submission {path} ({len(inputs)} questions); "
              "no gold available — scoring skipped")

    n_parsed = Counter()
    for inp in inputs:
        have = sum(1 for pid in preds.get(inp["query_id"], [])
                   if (PARSED / f"{pid}.json").exists())
        n_parsed[bool(have)] += 1
    print(f"\nquestions with >=1 parsed predicted paper: {n_parsed[True]}/{len(inputs)}")


if __name__ == "__main__":
    main()

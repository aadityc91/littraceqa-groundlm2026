# LitTraceQA — GroundLM @ EMNLP 2026 shared task

A system for the [LitTraceQA shared
task](https://groundlm.github.io/grouplm_emnlp2026/shared-tasks.html#littraceqa).

**The task.** Given a research question, find the paper(s) it is about out of a
pool of 27,487 (NeurIPS/ICLR/EMNLP/ACL/ICML/CVPR/ICCV/ECCV, 2024–25), point at
the exact place in the PDF the answer lives (page + table/figure number), and
answer it. Scored independently: paper-set F1, evidence-locator F1,
multiple-choice accuracy, freeform exact match, and table row/cell accuracy;
the official ranking metric is the mean of paper F1, evidence F1 and an answer
score. Dev is 55 questions, test 71. **Submission deadline: 2026-08-16 16:59 UTC**
(per the OpenReview invitation).

The hard part is that **the input at inference time does not say which kind of
question it is**. Gold data has a `task_family` field; the released inputs do
not. Everything downstream depends on inferring it.

## What the pipeline actually does

```
  data/data/paper_metadata.jsonl  (27,487 titles + abstracts)
                 |
        [ retrieval.py ]  BM25 (bm25s, acronym-safe tokenizer + title-initialism
                 |         aliases) + dense (arctic-embed-m, CPU), cached indexes
                 |
        [ families.py ]   infer the family from question text alone:
                 |          corpus scan?  table schema naming papers/methods?
                 |          >=2 method names in its question cluster?
                 v
  === STAGE 1c (run_stage1c.py) -> runs/stage1c.jsonl : WHICH PAPERS ===
        single_paper  -> LLM picks 1 from a blended top-12
        multi_paper   -> LLM maps each named method ("TCM", "IMM") to the paper
                         that introduces it (no kNN padding; see FILL_TO)
        corpus_scan   -> scan.py: venue/year filter -> LLM abstract screen ->
                         fetch+parse the shortlist -> full-text check per paper
                 |
        [ fetch_pdfs.py / proceedings.py / fetch_alt.py ]  get the PDFs
        [ parse_pdfs.py ]  per-page text (pymupdf4llm, correct column order)
                 |          + a table/figure caption index -> cache/parsed/
                 v
  === STAGE 2 (run_stage2.py) -> runs/stage2.jsonl : WHERE + WHAT ===
        per paper: LLM reads the caption index + the WHOLE paper (pages.py)
                   -> evidence locators + extracted facts
        tables.py: render the cited object's page to PNG, VLM-transcribe it,
                   verify every emitted number against the page's text layer
        synthesis: one LLM call -> multiple_choice / freeform / table rows
        verify:    a second pass that changes an answer only on contradiction
        guards:    validate_evidence() drops locators whose object isn't in the
                   parse; the entailment gate audits each answer against the
                   raw text of its own cited pages; check_submission() checks
                   the file against the spec
```

Both stages are **cache-backed and deterministic**: every LLM call is keyed by
`sha256(prompt)` under `cache/llm/`, so a re-run with a warm cache reproduces
its numbers exactly and costs nothing. Changing a prompt invalidates that
prompt's cache — a full re-run is a real expense, which is why prompt changes
are deliberate rather than casual.

## Running

```bash
python src/run_stage1c.py     # dev: paper retrieval  -> runs/stage1c.jsonl
python src/run_stage2.py      # dev: evidence+answers -> runs/stage2.jsonl
```

### Test-day runbook (all five steps, in order)

PDF acquisition is a **separate required step** between the stages — stage 2 has
no fetch path and silently emits no evidence for a paper it cannot parse. Pass
`--tag` to *every* step: without it the fetch steps operate on dev papers and
ignore the test predictions.

```bash
T=data/data/test.jsonl
python src/run_stage1c.py --inputs $T --tag test   # -> runs/stage1c_test.jsonl
python src/fetch_pdfs.py            --tag test     # predicted papers -> pdfs/
python src/proceedings.py           --tag test     # official 2025 copies (see below)
python src/parse_pdfs.py                           # -> cache/parsed/
python src/run_stage2.py  --inputs $T --tag test   # -> runs/stage2_test.jsonl
```

**Do not skip `proceedings.py`, and run it before `parse_pdfs.py`.** It replaces
preprint substitutes with the official conference copy and purges the parse/page
image/VLM caches tied to the old pagination. Gold pages agree ~41% on an arXiv
substitute versus ~69–76% on the official copy, and `page` is part of the scored
evidence key — so skipping this step silently costs a large slice of evidence F1.
`fetch_pdfs.py` now tries the mirror before arXiv, so this pass mainly catches
papers whose PDFs were fetched by an earlier run.

`runs/stage2_test.jsonl` is the submission. Scoring is skipped automatically
when no gold covers the inputs; the structural `submission check` still runs and
is the only validation of the file's shape.

Budget roughly **1 hour of LLM time per 55 questions** (measured: 345 calls in
39.5 min at 4 workers), plus PDF fetching, which is the slow and least
predictable part — arXiv fallback sleeps ~8s per paper and backs off 60s+ on
429. Fetch early; the LLM stages are cheap by comparison.

Every run also writes an immutable stamped copy to
`runs/history/<stage>_<utc>_<gitsha>.jsonl` plus a `.metrics.json` carrying a
provenance block. A `-dirty` sha means the run came from uncommitted code.

## Current dev scores

Scored with the **2026-08-04 official evaluator** (which added `equation_id` /
`citation_id` to the evidence key):

| metric | value |
|---|---|
| paper F1 (macro) | 0.840 |
| evidence F1 (macro) | 0.468 |
| multiple-choice accuracy | 0.902 |
| freeform exact match | 0.500 |
| table row F1 (macro) | 0.533 |
| table cell accuracy (micro) | 0.370 |

Verified by `python reproduce.py --tier 0`, which recomputes these from the
committed predictions using the organizers' evaluator.

Neither challenge split contains freeform questions, so that metric does not
affect the final ranking.

## Test submission status (2026-08-07)

`runs/stage2_test.jsonl` — **official validator: valid, 71 predictions.**
Scored by the organizers' online evaluator: **composite 0.577** (paper F1 0.762,
evidence F1 0.441, MC 0.920, table row 0.421, table cell 0.287). Leaderboard
standings move throughout the window; see the evaluator Space for current. 200/200 predicted papers fetched (0 failures), 42/42
ICLR/NeurIPS/ICML replaced with official proceedings copies, 200/200 parsed.

`test_extra.jsonl` (4,901 questions, evidence not scored) is **not attempted** —
it implies on the order of 10-20k unique PDFs, which the acquisition path cannot
reach. It would need an abstract-only variant of the pipeline.

The gains come from the page-selection rewrite in `src/pages.py` (gold-page
recall 52.6% → 100%); see
`research/pageselect_experiment.py` (re-run by `reproduce.py` tier T1). Cell *values*
(micro 10/27) did not improve — that work fixed which rows we emit, not the
numbers inside them.

## Where things are

| path | what |
|---|---|
| `src/run_stage1c.py`, `src/run_stage2.py` | the two live runners |
| `src/run_stage1.py`, `src/run_stage1b.py` | **superseded**; kept as the fusion-tax diagnostic and the no-LLM ablation for the paper |
| `src/llm.py` | the sandboxed `claude -p` boundary + response cache |
| `cache/` | LLM responses, parsed PDFs, page images, retrieval indexes (gitignored) |
| `REPRO.md` | environment, sandbox policy, dev-fit disclosures |
| `reproduce.py` | tiered verification of the paper's central claims |
| `the paper` | integrity audit trail, newest round first |

## The entailment gate

Before emit, each MC and freeform answer is audited against **only the raw
parsed text of the pages it itself cites** — no pipeline-derived facts or
transcripts, and the auditor is told to ignore anything it knows about these
papers from pretraining. This is the pipeline's one real answer-grounding
check; the older "verify" pass re-reads the pipeline's own transcripts and so
can only detect self-inconsistency.

```bash
python src/run_stage2.py                          # --entailment report (default)
python src/run_stage2.py --entailment enforce     # withdraw unsupported claims
python src/run_stage2.py --entailment off
```

`report` records verdicts (with supporting quotes) to
`runs/history/*.entailment.json` and leaves answers untouched. On dev, only
20/41 MC and 11/26 freeform answers are supported by their own cited source
text — and the verdict predicts correctness strongly (freeform: 64% correct
when supported, 20% when not).

**`enforce` costs points and always will**: MC 0.854 → 0.463, freeform
0.385 → 0.269. The task metric gives no credit for abstaining, so withdrawing a
claim can only turn "unsupported but correct" into "blank and wrong." Use
`enforce` for a provenance-clean run to cite, not for a scored submission.

## Known open issues

- **Evidence is the weakest scored component** (dev 0.468, test 0.441). We
  previously treated ~0.58 as a ceiling imposed by PDF-version mismatch — gold
  locators annotated against revisions we cannot always fetch. That inference
  was withdrawn: it was derived from our own failure modes, which cannot bound
  what is achievable. The mechanism is real (~32/108 dev misses) but is not a
  proven ceiling, and `fetch_alt.py` still pulls the *latest* arXiv revision
  rather than the annotation-era one.
- **Table cell values, not rows.** Row F1 is 0.533 (dev) / 0.421 (test) while
  cell accuracy is 0.374 / 0.242 macro — the values inside matched rows are the
  weak point, and the macro figure is what feeds the official composite.
- **Equation and raster-only content has no text-layer signal.** The equation
  body is often absent from extraction entirely, so those questions need the VLM
  on the page image. `tables.py` renders pages already; the path is not wired
  for equations.
- **The entailment gate does not predict correctness.** It measures whether an
  answer is grounded in its own citation, which on this data is close to
  independent of whether the answer is right (MC: 22/25 supported correct vs
  15/16 unsupported). Reported as a negative result in the paper.
- **`pdfs_alt/` is in git history** (41 PDFs, 296MB) from two July commits,
  though untracked now. A history rewrite is required before any public push.
- **`test_extra` (4,901 questions) not attempted** — it implies 10-20k unique
  PDFs, beyond the acquisition path. It is optional per the organizers.

## Reproducing

`reproduce.py` verifies the claims in the system paper at whatever depth your
artifacts allow, degrading to `skip` (never silent success) when something is
missing:

```bash
python reproduce.py            # all tiers available locally
python reproduce.py --tier 0   # repo + released dataset only: no PDFs, no model
```

| tier | needs | checks |
|---|---|---|
| T0 | repo + HF dataset | released gold verified by hash; every paper metric recomputed from committed predictions with the **organizers'** evaluator; submission passes the organizers' validator; artifacts carry provenance |
| T1 | `cache/parsed/` | the page-selection measurement (52.6% → 100%) |
| T2 | `cache/llm/`, `pdfs/` | full stage-2 replay: expects **zero cache misses** and byte-identical output |

The response cache for T2 is published as a [release
asset](https://github.com/aadityc91/littraceqa-groundlm2026/releases/tag/v1.0)
(`cache-llm.tar.gz`, sha256 pinned in the release notes) — extract into
`cache/llm/`. It is released separately from the code tree because its
vision-model entries contain verbatim transcriptions of tables from the source
papers. PDFs and parses are reacquired locally via `src/fetch_pdfs.py`,
`src/proceedings.py` and `src/parse_pdfs.py`.

All six checks pass at submission, T2 included.

Note T1 is pinned to the stage-1c artifact it was measured against
(`PAGESELECT_PREDS` overrides). The evaluation units depend on which papers
stage 1 retrieved, so running it against later predictions measures something
subtly different — the harness caught exactly that when stage 1 changed.

## System paper

The camera-ready source and PDF of the system paper are in [`paper/`](paper/):
*PageRecall: Measuring Page Selection in Literature-Grounded Question Answering*,
GroundLM 2026 (EMNLP 2026 workshop), shared-task system paper, team Everest.
Build it with `latexmk -pdf littraceqa_system.tex` inside `paper/`; the
citation entry is `paper/chauhan-2026-pagerecall.bib`.

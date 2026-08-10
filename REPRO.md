# Reproducibility statement

## Environment
- Python 3.12 via `uv venv .venv`; exact package versions in
  `requirements.lock.txt` (bm25s 0.3.9, sentence-transformers 5.6.0,
  pymupdf/pymupdf4llm 1.28, PyStemmer, rank-bm25, pandas/pyarrow).
- LLM: claude CLI, model pinned to `claude-sonnet-5` (src/llm.py: MODEL);
  the CLI version actually used is recorded at runtime into each run's
  `runs/history/*.metrics.json` provenance block. Decoding parameters are CLI
  defaults (no seed control exposed); exact reproduction of LLM outputs
  therefore requires the response cache (`cache/llm/`, keyed
  sha256(prompt) + cache-generation prefix).
- Dense encoder: Snowflake/snowflake-arctic-embed-m-v1.5 (CPU).

## LLM sandbox (integrity-critical)
All `claude -p` calls run with: cwd = an empty directory (text) or a temp
directory containing exactly one page image (vision); explicit
`--disallowedTools` covering all file/shell/web/agent/skill tools (vision
calls re-allow Read scoped to `./page.png` only — other paths are denied);
`--strict-mcp-config` so no user-level MCP connectors load; a sanitized child
environment (`CLAUDE*`/`MCP_*`/`ANTHROPIC_BASE_URL` stripped) so a parent
Claude agent session cannot inject host tools or plugins; `--model` pinned.
Verified by adversarial probes.
Pre-sandbox responses (which had workspace access and, in >=2 cases, read dev
gold) are quarantined in `cache/llm_quarantine_20260722.tar.gz` and are not
used by any current run; the cache-generation prefix (`g2_`) makes reuse
impossible.

## Data
- Task data: clone of hf.co/datasets/LitTraceQA/LitTraceQA into `data/`
  (LFS files fetched via HTTPS resolve endpoints).
- PDFs (not redistributable): fetched by `src/fetch_pdfs.py` (direct
  publisher URLs -> arXiv fuzzy-title fallback), `src/proceedings.py`
  (official ICLR/NeurIPS/PMLR 2025 mirrors), `src/fetch_alt.py` (arXiv
  alternate versions). Web sources are volatile; fetched PDFs are cached
  locally under `pdfs/`, `pdfs_alt/`.

## Running

```
python src/run_stage1c.py                      # dev: paper retrieval  -> runs/stage1c.jsonl
python src/run_stage2.py                       # dev: evidence+answers -> runs/stage2.jsonl
python src/run_stage1c.py --inputs <test.jsonl> --tag test
python src/run_stage2.py  --inputs <test.jsonl> --tag test   # -> runs/stage2_test.jsonl
```
`--gold` defaults to the dev gold; when the gold file is absent or does not
cover the inputs (the released-test-set case) both stages skip scoring and just
emit predictions. Stage 2 always runs a report-only structural check of the
emitted file against `data/docs/format.md` — on a test run that check is the
only shape validation, since the evaluator cannot run without gold.

## Dev-fit disclosures (hyperparameters chosen on the 55-question dev set)
1. Family set sizes: single -> 1 paper; multi -> the LLM-mapped cluster, dense-
   kNN-filled to 4 and capped at 5 (`run_stage1c.solve_component`). Note
   `config.FAMILY_K` is NOT the live setting — it is read only by the
   superseded `run_stage1.py` fusion-tax diagnostic.
2. `families.py` method-mention stoplist (~70 entries curated from dev
   misses) and family-inference rules (corpus-scan regex, table-schema
   keywords, component-span >= 2 threshold).
3. `names.py` tier weights {3.0, 2.5, 1.5, 0.75}, ctx_lambda 2.0, top_n.
4. Retrieval constants (BM25 k1/b, candidate depths, RRF k), the
   acronym-preserving tokenizer and title-initialism alias field.
5. Stage-2 context budgets (4 pages x 4000 chars, facts[:8], evidence[:3],
   <=3 transcripts + content-rescue cap 5), prompt wording including the
   freeform "shortest sufficient answer" style and table label-cleanup rules,
   dual-version transcription, conservative verify policy.
6. Scan-stage depths (600/60 candidates, 15 shortlist, 3 pages, <=2 evidence).
7. Evidence locator conventions read off dev gold: `"Equation 0"` for an
   equation carrying no printed number, and the assumption that every gold
   `citation_context`/`equation_algorithm` entry carries an id (used to drop
   id-less entries that cannot match). Both are formatting conventions, not
   answer content, but neither is documented in format.md.
8. Parsing: strict/loose caption passes, 1-indexed PDF page convention
   (validated against dev gold), VLM DPI 180->250 with 0.8 verification
   threshold, official-PDF preference (motivated by dev page-agreement
   analysis).

## Dev/test asymmetries (disclosed)
- Dev gold-paper PDFs were fetched for evidence-stage development; at test
  time the same fetch machinery runs on predicted/shortlisted papers only.
  Scan-question recall depends on fetch success, which may differ at test.
- Transductive components (question clustering, family inference) recompute
  on the test batch by design.

## Run traceability
- Every stage1c/stage2 run writes an immutable copy of predictions +
  official-evaluator metrics to `runs/history/<stage>_<utcstamp>_<gitsha>.*`.
  A `-dirty` suffix on the sha means the run came from uncommitted code.
- `reproduce.py` verifies the paper's central claims against these artifacts;
  run it from the repository root (see README, "Reproducing").

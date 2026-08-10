"""Stage 1c: LLM selection on top of stage-1b candidate generation.

single_paper  -> LLM picks the referenced paper from blended top-12 candidates
multi_paper   -> LLM maps each component method name to its paper (candidates
                 from the tier matcher), cluster = mapped set
corpus_scan   -> LLM screens venue/year-filtered BM25 top-40 against criterion

Defaults to the dev split. For the released test set:
    python src/run_stage1c.py --inputs data/data/test.jsonl --tag test
which writes runs/stage1c_test.jsonl and skips scoring (no gold ships with it).
"""
import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import config
import corpus
import families
import llm
import names
import retrieval

VENUES = ("ACL", "NAACL", "EMNLP", "NeurIPS", "ICLR", "ICML", "CVPR", "ICCV",
          "ECCV")  # ordered: venue pick must not depend on set iteration order

# Pad an LLM-mapped multi-paper cluster up to this many papers with dense-kNN
# neighbours. 1 = emit only what the model actually mapped (no padding).
# See solve_component for why the dev-fitted value of 4 does not transfer.
FILL_TO = int(os.environ.get("LITTRACE_FILL_TO", "1"))
MAX_CLUSTER = int(os.environ.get("LITTRACE_MAX_CLUSTER", "5"))


def blended_candidates(q, bm25, papers, paper_ids, n=12):
    q_scores = {pid: info["score"] for pid, info in
                retrieval.retrieve_bm25(bm25, q, paper_ids, top_k=100).items()}
    top = max(q_scores.values(), default=0.0) or 1.0
    blended = {pid: 2.0 * s / top for pid, s in q_scores.items()}
    for idx, m in enumerate(families.method_mentions(q)):
        for pid, w in names.name_candidates(m, papers, q_scores, top_n=4):
            blended[pid] = blended.get(pid, 0.0) + w / (1 + idx)
    return [pid for pid, _ in sorted(blended.items(), key=lambda x: -x[1])[:n]]


def scan_candidates(q, bm25, papers, paper_ids, n=40):
    venue = next((v for v in VENUES
                  if re.search(rf"\b{v}\b", q, re.IGNORECASE)), None)
    year_m = re.search(r"\b(202[3-6])\b", q)
    res = retrieval.retrieve_bm25(bm25, q, paper_ids, top_k=400)
    meta = {p["paper_id"]: p for p in papers}
    out = []
    for pid, _ in sorted(res.items(), key=lambda x: x[1]["rank"]):
        p = meta[pid]
        if venue and p["venue"] != venue:
            continue
        if year_m and str(p["year"]) != year_m.group(1):
            continue
        out.append(pid)
        if len(out) == n:
            break
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="LitTraceQA stage 1c: paper retrieval")
    ap.add_argument("--inputs", default=None,
                    help="question inputs JSONL (default: dev validation_inputs)")
    ap.add_argument("--gold", default=None,
                    help="gold JSONL for scoring (default: dev validation); "
                         "scoring is skipped when it is absent or does not "
                         "cover the inputs")
    ap.add_argument("--tag", default="",
                    help="output-name suffix, e.g. --tag test writes "
                         "runs/stage1c_test.jsonl")
    return ap.parse_args(argv)


def main(args=None):
    args = args or parse_args()
    stage = "stage1c" + (f"_{args.tag}" if args.tag else "")
    import runlog
    runlog.single_instance(stage)
    papers = corpus.load_pool()
    meta = {p["paper_id"]: p for p in papers}
    paper_ids = [p["paper_id"] for p in papers]
    inputs, gold = corpus.load_questions(args.inputs, args.gold)
    inputs_by_id = {i["query_id"]: i for i in inputs}

    fams = families.infer_families(inputs)
    bm25 = retrieval.build_or_load_bm25(papers)
    pool_emb = retrieval.build_or_load_embeddings(papers)
    idx_of = {pid: i for i, pid in enumerate(paper_ids)}
    comp = families.group_questions(inputs)
    comp_members = defaultdict(list)
    for i in inputs:
        comp_members[comp[i["query_id"]]].append(i["query_id"])

    # ---- build tasks ----
    def solve_single(inp):
        qid, q = inp["query_id"], inp["question"]
        cands = blended_candidates(q, bm25, papers, paper_ids)
        prompt = (
            "A question refers to exactly one specific research paper (the paper the "
            "answer comes from). Pick it from the candidates.\n\n"
            f"Question: {q}\n\nCandidates:\n"
            + llm.format_candidates([meta[c] for c in cands])
            + '\n\nReturn {"paper_id": "<id>"} — the single paper the question is about. '
            "If none fits, pick the most plausible.")
        try:
            pid = llm.ask_json(prompt, tag=f"single_{qid}").get("paper_id")
        except Exception as e:
            print(f"  LLM fail {qid}: {e}", file=sys.stderr)
            pid = cands[0] if cands else None
        return qid, [pid] if pid in meta else (cands[:1] if cands else [])

    def solve_component(cid):
        import scan as scan_mod
        qids = [q for q in comp_members[cid]
                if fams[q] == "multi_paper"
                and not scan_mod.is_scan_question(inputs_by_id[q])]
        if not qids:
            return []
        name_freq = defaultdict(int)
        for qid in qids:
            for m in families.method_mentions(inputs_by_id[qid]["question"]):
                name_freq[m] += 1
        context = " ".join(inputs_by_id[q]["question"] for q in qids)
        ctx_scores = {pid: info["score"] for pid, info in
                      retrieval.retrieve_bm25(bm25, context, paper_ids, top_k=500).items()}
        cand_ids = []
        for name in name_freq:
            cand_ids += [pid for pid, _ in
                         names.name_candidates(name, papers, ctx_scores, top_n=6)]
        cand_ids += [pid for pid, _ in
                     sorted(ctx_scores.items(), key=lambda x: -x[1])[:10]]
        cand_ids = list(dict.fromkeys(cand_ids))
        questions = "\n".join(f"- {inputs_by_id[q]['question']}" for q in qids[:6])
        prompt = (
            "These related questions ask about a cluster of research papers, referring "
            "to methods by name/acronym. Map each method name to the paper that "
            "INTRODUCES it. Acronyms are often built from the title's word initials, "
            "e.g. a method 'CoT' introduced by a paper titled 'Chain-of-Thought "
            "Prompting...'. Names may be baselines without a pool paper — map "
            "those to null.\n\n"
            f"Method names: {sorted(name_freq)}\n\nQuestions:\n{questions}\n\n"
            "Candidates:\n" + llm.format_candidates([meta[c] for c in cand_ids])
            + '\n\nReturn {"mapping": {"<name>": "<paper_id or null>", ...}}')
        try:
            mapping = llm.ask_json(prompt, tag=f"comp{cid}").get("mapping", {})
            cluster = list(dict.fromkeys(
                pid for pid in mapping.values() if pid and pid in meta))
        except Exception as e:
            print(f"  LLM fail comp{cid}: {e}", file=sys.stderr)
            cluster = []
        if not cluster:
            cluster = cand_ids[:FILL_TO]
        elif len(cluster) < FILL_TO:
            # Fill with dense kNN around the mapped papers: cluster members are
            # topical neighbours (comparison baselines share the topic even when
            # the questions never name them).
            #
            # FILL_TO=4 was fitted to dev, where gold multi-paper sets are 4
            # papers in 27/29 cases. It does not transfer: on the challenge test
            # split the LLM maps a median of 2 papers per component, and padding
            # those to 4 with topical neighbours cost us paper precision
            # 0.840 (dev) -> 0.453 (test) while recall held at 0.773. Emitting
            # papers the model never actually identified is indefensible on its
            # own terms, so the default no longer pads.
            import numpy as np
            centroid = pool_emb[[idx_of[p] for p in cluster]].mean(axis=0)
            centroid /= np.linalg.norm(centroid) or 1.0
            sims = pool_emb @ centroid
            for j in np.argsort(-sims):
                if len(cluster) >= FILL_TO:
                    break
                pid = paper_ids[j]
                if pid not in cluster:
                    cluster.append(pid)
        return [(qid, cluster[:MAX_CLUSTER]) for qid in qids]

    import scan
    scan_results = scan.run_all(inputs, papers, bm25, paper_ids)

    def solve_scan(inp):
        qid = inp["query_id"]
        deep = scan_results.get(qid)
        if deep and deep.get("papers"):
            return qid, deep["papers"]
        return qid, scan_candidates(inp["question"], bm25, papers, paper_ids)[:4]

    import scan as scan_mod
    singles, scans, comps = [], [], set()
    for i in inputs:
        qid = i["query_id"]
        if fams[qid] == "hidden_source_single_paper":
            singles.append(i)
        elif scan_mod.is_scan_question(i):
            scans.append(i)
        else:
            comps.add(comp[qid])

    def _guard(fn, fallback):
        # one bad question must not kill the whole run: ex.map re-raises on
        # iteration and every other result would be lost with it
        def wrapped(arg):
            try:
                return fn(arg)
            except Exception as e:
                label = arg["query_id"] if isinstance(arg, dict) else arg
                print(f"  FATAL {fn.__name__} {label}: {e!r} — emitting empty",
                      file=sys.stderr)
                return fallback(arg)
        return wrapped

    preds = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for qid, pids in ex.map(
                _guard(solve_single, lambda i: (i["query_id"], [])), singles):
            preds[qid] = pids
        for qid, pids in ex.map(
                _guard(solve_scan, lambda i: (i["query_id"], [])), scans):
            preds[qid] = pids
        for pairs in ex.map(
                _guard(solve_component, lambda c: []), sorted(comps)):
            for qid, pids in pairs:
                preds[qid] = pids

    for i in inputs:
        if not preds.get(i["query_id"]):
            print(f"  EMPTY PREDICTION {i['query_id']}", file=sys.stderr)

    import shutil

    import runlog
    config.RUNS.mkdir(exist_ok=True)
    path = config.RUNS / f"{stage}.jsonl"
    # atomic: stage 2 reads this file; a torn rewrite at a line boundary
    # silently yields empty predictions downstream
    runlog.atomic_write(path, "".join(
        json.dumps({
            "query_id": i["query_id"],
            "gold_papers": [{"paper_id": pid} for pid in preds.get(i["query_id"], [])],
            "evidence": [], "answer": {}}) + "\n"
        for i in inputs))

    versioned = runlog.version_stamp(stage)
    shutil.copy(path, versioned)

    if not gold:  # test-set run: predictions stand on their own, no scoring
        print(f"wrote {path} ({len(inputs)} questions); no gold available — "
              "scoring skipped")
        return

    out = subprocess.run([sys.executable, str(config.EVALUATOR),
                          "--gold", str(args.gold or config.VALIDATION_PATH),
                          "--pred", str(versioned)],
                         capture_output=True, text=True, check=True)
    report = json.loads(out.stdout)
    report["provenance"] = {"model": llm.MODEL, "cache_gen": llm.CACHE_GEN,
                            "cli_version": llm.cli_version()}
    versioned.with_suffix(".metrics.json").write_text(
        json.dumps(report, indent=1))
    m = report["metrics"]
    print(f"official: P={m['paper_precision_macro']:.3f} "
          f"R={m['paper_recall_macro']:.3f} F1={m['paper_f1_macro']:.3f}")

    gold_sets = {g["query_id"]: {p["paper_id"] for p in g["gold_papers"]} for g in gold}
    for fam in ("hidden_source_single_paper", "multi_paper"):
        f1s, misses = [], []
        for g in gold:
            if g["task_family"] != fam:
                continue
            qid = g["query_id"]
            gs, ps = gold_sets[qid], set(preds.get(qid, []))
            c = len(gs & ps)
            f1 = 2 * c / (len(gs) + len(ps)) if c else 0.0
            f1s.append(f1)
            if f1 < 0.999:
                misses.append((qid, f1, c, len(gs)))
        print(f"{fam}: meanF1={sum(f1s)/len(f1s):.3f} (n={len(f1s)})")
        for qid, f1, c, n in misses:
            print(f"  {qid}: f1={f1:.2f} hit {c}/{n} | {inputs_by_id[qid]['question'][:70]}")


if __name__ == "__main__":
    main()

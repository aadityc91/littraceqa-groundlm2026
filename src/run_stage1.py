"""Stage 1 (SUPERSEDED as a submission path; kept as the fusion-tax diagnostic).

Builds indexes, runs retrieval policies, writes papers-only submissions,
scores them with the official evaluator, and prints the fusion-tax diagnostic
(BM25 vs dense vs RRF vs interpolation) that the system paper reports.

run_stage1c.py produces the paper predictions that stage 2 consumes; this file
is dev-only and its outputs (runs/stage1_*.jsonl) feed no downstream stage. It
is also the ONLY remaining user of config.FAMILY_K — stage 1c sets its own set
sizes (single -> 1 paper; multi -> the LLM-mapped cluster, filled to 4).
"""
import json
import subprocess
import sys

import numpy as np

import config
import corpus
import families
import retrieval


def paper_f1(gold_ids: set, pred_ids: list) -> float:
    if not pred_ids:
        return 0.0
    correct = len(gold_ids & set(pred_ids))
    p = correct / len(pred_ids)
    r = correct / len(gold_ids)
    return 2 * p * r / (p + r) if p + r else 0.0


def top_k_ids(results: dict[str, dict], k: int) -> list[str]:
    return [pid for pid, info in sorted(results.items(), key=lambda x: x[1]["rank"])][:k]


def write_submission(path, inputs, preds_by_qid):
    with open(path, "w") as fh:
        for inp in inputs:
            rec = {"query_id": inp["query_id"],
                   "gold_papers": [{"paper_id": pid} for pid in preds_by_qid[inp["query_id"]]],
                   "evidence": [], "answer": {}}
            fh.write(json.dumps(rec) + "\n")


def official_paper_metrics(path) -> dict:
    out = subprocess.run(
        [sys.executable, str(config.EVALUATOR),
         "--gold", str(config.VALIDATION_PATH), "--pred", str(path)],
        capture_output=True, text=True, check=True)
    m = json.loads(out.stdout)["metrics"]
    return {k.replace("paper_", ""): v for k, v in m.items() if k.startswith("paper_")}


def main():
    papers = corpus.load_pool()
    paper_ids = [p["paper_id"] for p in papers]
    inputs, gold = corpus.load_dev()

    # family inference accuracy (family is hidden at test time)
    fam_pred = families.infer_families(inputs)
    fam_ok = sum(fam_pred[g["query_id"]] == g["task_family"] for g in gold)
    print(f"family inference: {fam_ok}/{len(gold)} correct")
    for g in gold:
        if fam_pred[g["query_id"]] != g["task_family"]:
            print(f"  MISS {g['query_id']}: pred={fam_pred[g['query_id']]} "
                  f"gold={g['task_family']} | {g['question'][:80]}")

    print("building/loading indexes...")
    bm25 = retrieval.build_or_load_bm25(papers)
    pool_emb = retrieval.build_or_load_embeddings(papers)
    q_embs = retrieval.encode_queries([i["question"] for i in inputs])

    sparse_runs, dense_runs = {}, {}
    for inp, q_emb in zip(inputs, q_embs):
        qid = inp["query_id"]
        sparse_runs[qid] = retrieval.retrieve_bm25(bm25, inp["question"], paper_ids)
        dense_runs[qid] = retrieval.retrieve_dense(q_emb, pool_emb, paper_ids)

    policies = {
        "bm25": lambda q: sparse_runs[q],
        "dense": lambda q: dense_runs[q],
        "rrf": lambda q: retrieval.rrf(sparse_runs[q], dense_runs[q]),
        "interp03": lambda q: retrieval.interpolate(sparse_runs[q], dense_runs[q], 0.3),
        "interp05": lambda q: retrieval.interpolate(sparse_runs[q], dense_runs[q], 0.5),
        "interp07": lambda q: retrieval.interpolate(sparse_runs[q], dense_runs[q], 0.7),
    }

    config.RUNS.mkdir(exist_ok=True)
    gold_sets = {g["query_id"]: {p["paper_id"] for p in g["gold_papers"]} for g in gold}
    ks = {i["query_id"]: config.FAMILY_K[fam_pred[i["query_id"]]] for i in inputs}

    print(f"\n{'policy':10s} {'P':>6s} {'R':>6s} {'F1':>6s}   (official evaluator, macro)")
    per_query_f1 = {}
    for name, fn in policies.items():
        preds = {i["query_id"]: top_k_ids(fn(i["query_id"]), ks[i["query_id"]])
                 for i in inputs}
        path = config.RUNS / f"stage1_{name}.jsonl"
        write_submission(path, inputs, preds)
        m = official_paper_metrics(path)
        print(f"{name:10s} {m['precision_macro']:6.3f} {m['recall_macro']:6.3f} "
              f"{m['f1_macro']:6.3f}")
        per_query_f1[name] = {q: paper_f1(gold_sets[q], p) for q, p in preds.items()}

    # candidate-generation headroom for the reranker stage
    for depth in (20, 50, 100):
        recs = []
        for g in gold:
            qid = g["query_id"]
            union = set(top_k_ids(sparse_runs[qid], depth)) | set(top_k_ids(dense_runs[qid], depth))
            recs.append(len(gold_sets[qid] & union) / len(gold_sets[qid]))
        print(f"union recall@{depth}: {np.mean(recs):.3f}")

    # ---- fusion-tax diagnostic (per-query, at family-k) ----
    print("\nFusion-tax diagnostic (per-query paper-F1 at family-k):")
    fams = {g["query_id"]: g["task_family"] for g in gold}
    for fam in ("hidden_source_single_paper", "multi_paper"):
        qids = [q for q in fams if fams[q] == fam]
        s, d = per_query_f1["bm25"], per_query_f1["dense"]
        quad = {"both_win": 0, "sparse_only": 0, "dense_only": 0, "both_fail": 0}
        for q in qids:
            key = ("both_win" if s[q] > 0 and d[q] > 0 else
                   "sparse_only" if s[q] > 0 else
                   "dense_only" if d[q] > 0 else "both_fail")
            quad[key] += 1
        print(f"  {fam} (n={len(qids)}): {quad}")
        for pol in ("rrf", "interp05", "interp07"):
            f = per_query_f1[pol]
            taxed = sum(1 for q in qids if max(s[q], d[q]) - f[q] > 1e-9)
            helped = sum(1 for q in qids if f[q] - max(s[q], d[q]) > 1e-9)
            mean_best = np.mean([max(s[q], d[q]) for q in qids])
            mean_f = np.mean([f[q] for q in qids])
            print(f"    {pol:9s}: taxed {taxed}/{len(qids)}, helped {helped}, "
                  f"meanF1 {mean_f:.3f} vs oracle-single {mean_best:.3f}")


if __name__ == "__main__":
    main()

"""Stage 1b: family-aware paper retrieval (SUPERSEDED by run_stage1c.py).

Kept as the no-LLM ablation baseline for the system paper: it is the same
family routing as stage 1c with the LLM selection steps removed. Its output
(runs/stage1b.jsonl) feeds no downstream stage.

single_paper  -> BM25 top-1 (best stage-1 policy on dev)
multi_paper   -> transductive cluster retrieval: per-method-name BM25 votes,
                 aggregated over the question's method-mention component
corpus_scan   -> venue/year-filtered BM25 over the question text
"""
import json
import re
import subprocess
import sys
from collections import defaultdict

import config
import corpus
import families
import names
import retrieval

# ordered, IDENTICAL to run_stage1c.py/scan.py: a two-venue question must
# resolve to the same venue in every module
VENUES = ("ACL", "NAACL", "EMNLP", "NeurIPS", "ICLR", "ICML", "CVPR", "ICCV",
          "ECCV")


def component_cluster(comp_qids, inputs_by_id, bm25, papers, paper_ids, k=4):
    """Aggregate per-method-name matcher evidence across a question component and
    return the top-k papers as the shared cluster prediction."""
    name_freq: dict[str, int] = defaultdict(int)
    for qid in comp_qids:
        for m in families.method_mentions(inputs_by_id[qid]["question"]):
            if names.canon(m):  # empty-canon names must not vote at all
                name_freq[m] += 1

    context = " ".join(inputs_by_id[qid]["question"] for qid in comp_qids)
    ctx_scores = {pid: info["score"] for pid, info in
                  retrieval.retrieve_bm25(bm25, context, paper_ids, top_k=500).items()}

    votes: dict[str, float] = defaultdict(float)
    for name, freq in name_freq.items():
        for pid, weight in names.name_candidates(name, papers, ctx_scores):
            votes[pid] += freq * weight
    return [pid for pid, _ in sorted(votes.items(), key=lambda x: -x[1])[:k]]


def corpus_scan_papers(question, bm25, papers, paper_ids, k=4):
    venue = next((v for v in VENUES
                  if re.search(rf"\b{v}\b", question, re.IGNORECASE)), None)
    year_m = re.search(r"\b(202[3-6])\b", question)
    res = retrieval.retrieve_bm25(bm25, question, paper_ids, top_k=200)
    meta = {p["paper_id"]: p for p in papers}
    ranked = sorted(res.items(), key=lambda x: x[1]["rank"])
    out = []
    for pid, _ in ranked:
        p = meta[pid]
        if venue and p["venue"] != venue:
            continue
        if year_m and str(p["year"]) != year_m.group(1):
            continue
        out.append(pid)
        if len(out) == k:
            break
    return out


def main():
    papers = corpus.load_pool()
    paper_ids = [p["paper_id"] for p in papers]
    inputs, gold = corpus.load_dev()
    inputs_by_id = {i["query_id"]: i for i in inputs}

    fams = families.infer_families(inputs)
    fam_ok = sum(fams[g["query_id"]] == g["task_family"] for g in gold)
    print(f"family inference: {fam_ok}/{len(gold)}")
    for g in gold:
        if fams[g["query_id"]] != g["task_family"]:
            print(f"  MISS {g['query_id']}: pred={fams[g['query_id']]} | {g['question'][:75]}")

    bm25 = retrieval.build_or_load_bm25(papers)
    comp = families.group_questions(inputs)
    comp_members: dict[int, list] = defaultdict(list)
    for i in inputs:
        comp_members[comp[i["query_id"]]].append(i["query_id"])

    preds = {}
    for i in inputs:
        qid, q = i["query_id"], i["question"]
        if fams[qid] == "hidden_source_single_paper":
            # blend question BM25 with name-match evidence when a method is named
            q_scores = {pid: info["score"] for pid, info in
                        retrieval.retrieve_bm25(bm25, q, paper_ids, top_k=100).items()}
            top_bm25 = max(q_scores.values(), default=0.0) or 1.0
            blended = {pid: 2.0 * s / top_bm25 for pid, s in q_scores.items()}
            # soft name boost, decayed by mention order (first mention = subject)
            for idx, m in enumerate(families.method_mentions(q)):
                for pid, weight in names.name_candidates(m, papers, q_scores):
                    blended[pid] = blended.get(pid, 0.0) + weight / (1 + idx)
            preds[qid] = [max(blended, key=blended.get)] if blended else []
        elif families.is_corpus_scan(q) and len(families.method_mentions(q)) < 2:
            preds[qid] = corpus_scan_papers(q, bm25, papers, paper_ids)
        else:
            preds[qid] = component_cluster(comp_members[comp[qid]], inputs_by_id,
                                           bm25, papers, paper_ids)

    config.RUNS.mkdir(exist_ok=True)
    path = config.RUNS / "stage1b.jsonl"
    with open(path, "w") as fh:
        for i in inputs:
            fh.write(json.dumps({
                "query_id": i["query_id"],
                "gold_papers": [{"paper_id": pid} for pid in preds[i["query_id"]]],
                "evidence": [], "answer": {}}) + "\n")

    out = subprocess.run([sys.executable, str(config.EVALUATOR),
                          "--gold", str(config.VALIDATION_PATH), "--pred", str(path)],
                         capture_output=True, text=True, check=True)
    m = json.loads(out.stdout)["metrics"]
    print(f"\nofficial: P={m['paper_precision_macro']:.3f} "
          f"R={m['paper_recall_macro']:.3f} F1={m['paper_f1_macro']:.3f}")

    # per-family breakdown + per-query misses
    gold_sets = {g["query_id"]: {p["paper_id"] for p in g["gold_papers"]} for g in gold}
    for fam in ("hidden_source_single_paper", "multi_paper"):
        f1s, misses = [], []
        for g in gold:
            if g["task_family"] != fam:
                continue
            qid = g["query_id"]
            gs, ps = gold_sets[qid], set(preds[qid])
            c = len(gs & ps)
            f1 = 2 * c / (len(gs) + len(ps)) if c else 0.0
            f1s.append(f1)
            if f1 < 0.999:
                misses.append((qid, f1, len(gs & ps), len(gs)))
        print(f"{fam}: meanF1={sum(f1s)/len(f1s):.3f} (n={len(f1s)})")
        for qid, f1, c, n in misses:
            print(f"  {qid}: f1={f1:.2f} hit {c}/{n} | {inputs_by_id[qid]['question'][:70]}")


if __name__ == "__main__":
    main()

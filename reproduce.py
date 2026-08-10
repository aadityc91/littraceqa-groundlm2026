#!/usr/bin/env python3
"""Verify the claims made in the system paper, at whatever depth the local
artifacts allow.

Reproduction of an LLM pipeline is not all-or-nothing: a reader with only the
repository can still check that our reported numbers follow from our committed
predictions, without an API key, without PDFs, and without trusting us. This
script makes that ladder explicit and reports PASS/FAIL per claim.

    T0  repository + released dataset      no network, no PDFs, no LLM
        -> the paper's headline metrics recomputed from committed artifacts
           with the organizers' own evaluator
    T1  + cache/parsed/                    parsed PDFs
        -> the page-selection measurement (52.6% -> 100% gold-page recall)
    T2  + cache/llm/ + pdfs/               response cache
        -> full replay of BOTH splits, expected bit-exact with zero cache
           misses, and the released cache archive checked to contain every
           call those runs consume
    T3  nothing cached                     network + LLM credentials
        -> full rebuild; not run here, see README

Usage:  python reproduce.py [--tier 0|1|2] [--verbose]
Exit code is non-zero if any attempted claim fails.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# Claims as printed in the paper (Table 1). Kept here deliberately so that
# drift between the paper and the artifacts is caught rather than silently
# tolerated.
PAPER_DEV = {
    "paper_precision_macro": 0.935,
    "paper_recall_macro": 0.809,
    "paper_f1_macro": 0.840,
    "evidence_precision_macro": 0.482,
    "evidence_recall_macro": 0.501,
    "evidence_f1_macro": 0.468,
    "multiple_choice_accuracy": 0.902,
    "freeform_exact_match": 0.500,
    "table_row_f1_macro": 0.533,
    "table_cell_accuracy_macro": 0.374,
    "table_cell_accuracy_micro": 0.370,
}
PAPER_TEST_COMPOSITE = 0.577          # from the official online evaluator
PAPER_PAGESELECT = {"baseline": 0.526, "final": 1.000}
TOL = 0.0006                          # paper reports 3 decimal places

OK, FAIL, SKIP = "PASS", "FAIL", "SKIP"
results: list[tuple[str, str, str]] = []


def record(name, status, detail=""):
    results.append((name, status, detail))
    mark = {OK: "  PASS", FAIL: "  FAIL", SKIP: "  skip"}[status]
    print(f"{mark}  {name}" + (f"\n        {detail}" if detail else ""))


def have(*paths) -> bool:
    return all((ROOT / p).exists() for p in paths)


def sh(*args, **kw):
    return subprocess.run(args, capture_output=True, text=True, cwd=ROOT, **kw)


# ----------------------------------------------------------------- tier 0

def t0_dataset_integrity():
    """The released files we evaluate against are the ones the organizers
    published — checked by hash, so a reader need not trust our copy."""
    expect = {
        "data/data/validation.jsonl":
            "daa5ed246c00a5e4bb571843baa985b6256700da8a7ae5695bd642dfd4298e41",
    }
    missing = [p for p in expect if not (ROOT / p).exists()]
    if missing:
        record("T0 dataset integrity", SKIP,
               f"not present: {missing[0]} — download the HF dataset into data/")
        return
    bad = []
    for path, want in expect.items():
        got = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if got != want:
            bad.append(f"{path}: {got[:16]}... != {want[:16]}...")
    record("T0 dataset integrity", FAIL if bad else OK, "; ".join(bad))


def t0_dev_metrics():
    """Recompute the paper's development numbers from the committed prediction
    file using the organizers' evaluator — not our own reimplementation."""
    pred = ROOT / "runs" / "stage2.jsonl"
    gold = ROOT / "data" / "data" / "validation.jsonl"
    ev = ROOT / "data" / "scripts" / "evaluate.py"
    if not (pred.exists() and gold.exists() and ev.exists()):
        record("T0 dev metrics vs paper Table 1", SKIP, "missing predictions or dataset")
        return
    out = sh(sys.executable, str(ev), "--gold", str(gold), "--pred", str(pred))
    if out.returncode != 0:
        record("T0 dev metrics vs paper Table 1", FAIL, out.stderr[:200])
        return
    got = json.loads(out.stdout)["metrics"]
    bad = [f"{k}: paper {v} vs artifact {got.get(k)!r}"
           for k, v in PAPER_DEV.items()
           if got.get(k) is None or abs(got[k] - v) > TOL]
    record("T0 dev metrics vs paper Table 1", FAIL if bad else OK,
           "; ".join(bad) if bad else
           f"all {len(PAPER_DEV)} metrics match to {TOL}")


def t0_submission_valid():
    """The submitted test file passes the organizers' own validator."""
    val = ROOT / "data" / "scripts" / "validate_submission.py"
    sub = ROOT / "runs" / "stage2_test.jsonl"
    inp = ROOT / "data" / "data" / "test.jsonl"
    meta = ROOT / "data" / "data" / "paper_metadata.jsonl"
    if not all(p.exists() for p in (val, sub, inp, meta)):
        record("T0 test submission validates", SKIP, "missing validator or splits")
        return
    out = sh(sys.executable, str(val), "--input", str(inp), "--pred", str(sub),
             "--paper-metadata", str(meta))
    ok = "valid" in (out.stdout + out.stderr).lower() and out.returncode == 0
    record("T0 test submission validates", OK if ok else FAIL,
           (out.stdout + out.stderr).strip().splitlines()[-1][:160])


def t0_provenance():
    """Every cited run artifact carries a provenance block; runs produced by
    uncommitted code are marked -dirty rather than claiming a clean sha."""
    hist = ROOT / "runs" / "history"
    if not hist.exists():
        record("T0 artifact provenance", SKIP, "runs/history/ absent")
        return
    metrics = sorted(hist.glob("*.metrics.json"))
    if not metrics:
        record("T0 artifact provenance", SKIP, "no metrics artifacts")
        return
    # These two predate the provenance block (added in audit round 4); they are
    # kept for the record and are not cited in the paper. Listed explicitly so
    # the exemption is auditable rather than a silent threshold.
    legacy = {
        "stage1c_20260723T064142Z_39e3651.metrics.json",
        "stage1c_20260725T072340Z_39e3651-dirty.metrics.json",
    }
    missing = [m.name for m in metrics
               if m.name not in legacy
               and "provenance" not in json.loads(m.read_text())]
    record("T0 artifact provenance", FAIL if missing else OK,
           f"{len(missing)} lack a provenance block: {missing[:3]}" if missing
           else f"{len(metrics) - len(legacy)} stamped, "
                f"{len(legacy)} pre-provenance legacy artifacts exempted")


def t0_package_matches_head():
    """The shipped archive must be built from the current tree.

    A stale package is invisible from inside the repository — everything here
    can be correct while the artifact a reader downloads predates it. This
    happened: the released archive once lacked the debias code and this very
    script, so the paper described a system the package did not contain.
    """
    tarball = ROOT / "dist" / "littraceqa-groundlm2026-code.tar.gz"
    if not tarball.exists():
        record("T0 shipped package matches HEAD", SKIP, "dist/ archive absent")
        return
    import tarfile
    head = sh("git", "rev-parse", "--short", "HEAD").stdout.strip()
    problems, checked = [], 0
    with tarfile.open(tarball) as tf:
        # Drop macOS AppleDouble sidecars: they are binary resource forks whose
        # names shadow the real files, and packing them ships junk to readers.
        names = [n for n in tf.getnames()
                 if "/._" not in n and not Path(n).name.startswith("._")]
        if len(names) != len(tf.getnames()):
            problems.append(f"{len(tf.getnames()) - len(names)} AppleDouble "
                            "sidecars in the archive (rebuild with "
                            "COPYFILE_DISABLE=1)")
        build = [n for n in names if Path(n).name == "BUILD.txt"]
        if not build:
            problems.append("no BUILD.txt recording the source commit")
        else:
            txt = tf.extractfile(build[0]).read().decode()
            got = next((l.split(":", 1)[1].strip() for l in txt.splitlines()
                        if l.startswith("Built from commit")), "")
            if got != head:
                problems.append(f"built from {got!r}, HEAD is {head!r}")
        prefix = "littraceqa-groundlm2026/"
        for n in names:
            rel = n[len(prefix):] if n.startswith(prefix) else n
            if not (rel.startswith(("src/", "research/")) or rel == "reproduce.py"):
                continue
            local = ROOT / rel
            if not local.is_file():
                continue
            member = tf.extractfile(n)
            if member is None:
                continue
            checked += 1
            if hashlib.sha256(member.read()).hexdigest() != \
                    hashlib.sha256(local.read_bytes()).hexdigest():
                problems.append(f"stale: {rel}")
    record("T0 shipped package matches HEAD", FAIL if problems else OK,
           "; ".join(problems[:4]) if problems
           else f"BUILD.txt at {head}, {checked} shipped source files identical")


# ----------------------------------------------------------------- tier 1

def t1_page_selection():
    """The paper's central measurement, recomputed. No LLM calls: it compares
    selector output against gold evidence pages directly."""
    if not have("cache/parsed", "research/pageselect_experiment.py"):
        record("T1 page-selection recall", SKIP,
               "cache/parsed/ absent — needs parsed PDFs (see README)")
        return
    try:
        import pages  # noqa: F401
        src = (ROOT / "research" / "pageselect_experiment.py").read_text()
        ns: dict = {}
        exec(compile(src.split("STRATEGIES = {")[0], "pageselect", "exec"), ns)
        units, inputs = ns["units"], ns["inputs"]
        if not units:
            record("T1 page-selection recall", SKIP, "no evaluable units")
            return
        base = ns["bm25_pages"]
        import pages as pg
        b = f = 0.0
        for qid, pid, parsed, gold_pages in units:
            q = inputs[qid]["question"]
            b += len(gold_pages & base(q, parsed)) / len(gold_pages)
            sel = {p["page"] for p in pg.select_pages(q, parsed)}
            f += len(gold_pages & sel) / len(gold_pages)
        b, f = b / len(units), f / len(units)
        bad = (abs(b - PAPER_PAGESELECT["baseline"]) > 0.002
               or abs(f - PAPER_PAGESELECT["final"]) > 0.002)
        bad = bad or len(units) != 97
        record("T1 page-selection recall", FAIL if bad else OK,
               f"baseline {b:.3f} (paper {PAPER_PAGESELECT['baseline']}), "
               f"final {f:.3f} (paper {PAPER_PAGESELECT['final']}), "
               f"n={len(units)} units (paper 97) — measured against the pinned "
               f"stage-1c artifact, since the unit set depends on which papers "
               f"stage 1 retrieved")
    except Exception as e:
        record("T1 page-selection recall", FAIL, repr(e)[:200])


# ----------------------------------------------------------------- tier 2

def t2_warm_cache_replay(verbose=False):
    """The strongest claim: with a warm cache the pipeline is bit-reproducible.
    Replays stage 2 into a scratch tree with the LLM restricted to cache hits;
    any miss means the run is not reproducible from the released cache."""
    if not have("cache/llm", "cache/parsed", "runs/stage1c.jsonl"):
        record("T2 warm-cache replay is bit-exact", SKIP,
               "cache/llm/ absent — the response cache is a separate archive")
        return
    scratch = ROOT / ".reproduce_tmp"
    probe = scratch / "probe.py"
    scratch.mkdir(exist_ok=True)
    (scratch / "runs").mkdir(exist_ok=True)
    import shutil
    shutil.copy(ROOT / "runs" / "stage1c.jsonl", scratch / "runs" / "stage1c.jsonl")
    test_preds = ROOT / "runs" / "stage1c_test.jsonl"
    if test_preds.exists():
        shutil.copy(test_preds, scratch / "runs" / "stage1c_test.jsonl")
    probe.write_text(f'''
import sys, json, pathlib
sys.path.insert(0, {str(ROOT / "src")!r})
import config
config.RUNS = pathlib.Path({str(scratch / "runs")!r})
import llm
MISS, USED = [], set()
def ask(prompt, tag="", image=None):
    p = llm._cache_path(prompt, tag)
    USED.add(p.name)
    if p.exists():
        return p.read_text()
    MISS.append(tag)
    raise RuntimeError("cache miss " + tag)
llm.ask = ask
import run_stage2
# Replay BOTH splits: the manifest must cover the calls the committed
# submission needs, not only the development run.
run_stage2.main(run_stage2.parse_args(["--mc-debias", "permute"]))
dev_miss = len(MISS)
if pathlib.Path({str(scratch / "runs" / "stage1c_test.jsonl")!r}).exists():
    run_stage2.main(run_stage2.parse_args(
        ["--inputs", {str(ROOT / "data" / "data" / "test.jsonl")!r},
         "--tag", "test", "--mc-debias", "permute"]))
pathlib.Path({str(scratch / "manifest.json")!r}).write_text(
    json.dumps({{"misses": len(MISS), "used": sorted(USED)}}))
print("CACHE_MISSES=" + str(len(MISS)))
''')
    out = sh(sys.executable, str(probe))
    text = out.stdout + out.stderr
    misses = None
    for line in text.splitlines():
        if line.startswith("CACHE_MISSES="):
            misses = int(line.split("=")[1])
    if misses is None:
        record("T2 warm-cache replay is bit-exact", FAIL,
               "replay did not complete: " + text.strip().splitlines()[-1][:160]
               if text.strip() else "no output")
    else:
        same = True
        for name, committed in (("stage2.jsonl", "stage2.jsonl"),
                                ("stage2_test.jsonl", "stage2_test.jsonl")):
            r, c = scratch / "runs" / name, ROOT / "runs" / committed
            if c.exists():
                same = same and r.exists() and r.read_text() == c.read_text()
        ok = misses == 0 and same
        record("T2 warm-cache replay is bit-exact", OK if ok else FAIL,
               f"cache misses={misses}, both splits identical to committed={same}")
        t2_cache_archive_covers(scratch / "manifest.json")
    shutil.rmtree(scratch, ignore_errors=True)


def t2_cache_archive_covers(manifest_path):
    """The released cache archive must contain every call the committed runs
    consume. Shipping a subset means the reproduction we advertise fails for
    everyone but us — which is exactly what happened when the archive predated
    the 182 option-permutation calls behind the submitted answers."""
    archive = ROOT / "dist" / "cache-llm.tar.gz"
    if not archive.exists():
        record("T2 cache archive covers both runs", SKIP, "dist archive absent")
        return
    if not manifest_path.exists():
        record("T2 cache archive covers both runs", SKIP, "replay produced no manifest")
        return
    used = set(json.loads(manifest_path.read_text())["used"])
    import tarfile
    with tarfile.open(archive) as tf:
        shipped = {Path(n).name for n in tf.getnames() if n.endswith(".txt")}
    missing = sorted(used - shipped)
    record("T2 cache archive covers both runs", FAIL if missing else OK,
           f"{len(missing)} of {len(used)} needed entries absent, e.g. "
           f"{missing[:2]}" if missing
           else f"all {len(used)} consumed entries present "
                f"({len(shipped)} shipped)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", type=int, default=2, choices=(0, 1, 2))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    print(f"Reproducing claims up to tier {args.tier}\n{'=' * 58}")
    t0_dataset_integrity()
    t0_dev_metrics()
    t0_submission_valid()
    t0_provenance()
    t0_package_matches_head()
    if args.tier >= 1:
        t1_page_selection()
    if args.tier >= 2:
        t2_warm_cache_replay(args.verbose)

    n_ok = sum(1 for _, s, _ in results if s == OK)
    n_fail = sum(1 for _, s, _ in results if s == FAIL)
    n_skip = sum(1 for _, s, _ in results if s == SKIP)
    print("=" * 58)
    print(f"{n_ok} passed, {n_fail} failed, {n_skip} skipped")
    if n_skip:
        print("Skipped claims need artifacts this checkout does not have; "
              "see README.md 'Reproducing'.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())

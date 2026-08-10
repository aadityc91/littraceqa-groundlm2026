"""Infer task family from inference-time inputs (family is absent at test time)."""
import re
from collections import Counter

# Words that look like method acronyms but are venues/metrics/datasets/common terms.
_NOT_A_METHOD = {
    # venues
    "ACL", "NAACL", "EMNLP", "NEURIPS", "ICLR", "ICML", "CVPR", "ICCV", "ECCV",
    "CVPR2023", "CVPR2024", "CVPR2025",
    # metrics / generic terms
    "FID", "DFID", "MAP", "AP", "LC", "IPC", "MCTS", "VAE", "MLP", "GPU", "LLM",
    "VLM", "JS", "F1", "NDCG", "QA", "AI", "NLP", "RL", "SVD", "II", "III", "IV",
    "FM", "DETR", "FDR", "MAL", "SGD", "ADAMW", "ADAM", "EMA",
    # eval datasets / benchmarks / base models (targets, not retrievable methods)
    "COCO", "CIFAR", "CIFAR-10", "CIFAR-100", "IMAGENET", "IMAGENET-256",
    "IMAGENET-64", "AIME", "MODELNET40", "ALPACAEVAL", "POPE", "GENEVAL",
    "TINY", "SUN", "RGB-D", "OMNI3D", "LLAVA", "LLAVA-1.5", "LLAMA", "LLAMA-7B",
    "GEMMA2", "GEMMA2-9B-INSTRUCT", "QWEN2.5", "GPT", "GPT-4", "SWIN",
    "NATURALQ", "MMLU",
    # generic tech terms / base LLMs / dimensionalities
    "RAG", "NRMSE", "3D", "2D", "GPT-4O", "GPT-4V", "CLAUDE", "GEMINI",
    "BENCH2DRIVE", "VAL2017", "AVG@64", "AIME2024",
    # benchmarks / datasets / generic architectures seen as stray mentions
    "API-BANK", "ARKITSCENES", "KITTI", "R-CNN", "VLA", "RESNET", "VIT", "BERT",
}


def method_mentions(question: str) -> list[str]:
    """Extract candidate method/system names (acronym-ish tokens) from a
    question. Leading digits are legal name characters (500xCompressor, 3DGS)
    — a letter-anchored regex extracted only the baseline for q_001 and
    mangled '3DGS' into 'DGS'. Pure numbers (years, counts) are rejected."""
    tokens = [t for t in re.findall(r"[A-Za-z0-9][\w².-]*[\w²]", question)
              if not re.fullmatch(r"[\d.,]+[BMKx]?", t, re.I)]
    seen, out = set(), []
    for tok in tokens:
        caps = sum(c.isupper() for c in tok)
        if caps < 2 and not (caps == 1 and any(c.isdigit() for c in tok)):
            continue
        base = re.sub(r"-(XL|L|B|X)$", "", tok, flags=re.I)
        key = base.upper()
        if key in _NOT_A_METHOD or re.fullmatch(r"[A-Z]", base):
            continue
        if key not in seen:
            seen.add(key)
            out.append(base)
    return _merge_variants(out)


def _merge_variants(mentions: list[str]) -> list[str]:
    """Drop mentions that are acronym variants of another mention in the same
    question (e.g. 'FiS-VLA' vs 'Fast-in-Slow': part 'FiS' == initials 'FIS')."""
    import names as names_mod

    def initials(m):
        return "".join(w[0] for w in re.findall(r"[A-Za-z][\w]*", m)).upper()

    out = []
    for a in mentions:
        dup = False
        for b in mentions:
            if a is b:
                continue
            for part in names_mod.sub_names(a) or [a]:
                pc = names_mod.canon(part)
                if len(pc) >= 3 and (pc == initials(b) or pc == names_mod.canon(b)):
                    # keep the longer name; on equal length keep exactly one
                    # (lexicographic tie-break) so mutual variants can't both drop
                    dup = (len(a) < len(b)
                           or (len(a) == len(b) and a > b))
                    break
            if dup:
                break
        if not dup:
            out.append(a)
    return out


def is_corpus_scan(q: str) -> bool:
    """Questions that ask to find papers by property rather than by name."""
    return bool(re.search(r"\b(which|what|among)\b.{0,60}\bpapers\b", q, re.I))


MAX_COMPONENT = 12


def group_questions(inputs: list[dict],
                    max_component: int = MAX_COMPONENT) -> dict[str, int]:
    """Union-find over shared method mentions: questions naming the same method
    fall into one component (the annotation clusters gold sets per component).
    Returns {query_id: component_id}.

    Components larger than `max_component` are SPLIT into singletons. The
    transductive assumption — "questions naming the same method share an
    annotation cluster, so solve them together" — is a small-batch property. It
    holds on dev (55 questions, components <= 10) and on the 71-question test
    split (60 components), but on the 4,901-question challenge split a single
    component absorbed 3,175 questions (65%) via chained common method names.
    `solve_component` shows the model only the first 6 questions of a component
    and applies the resulting cluster to ALL of them, so an unbounded component
    would assign one 4-paper guess to two thirds of the split. Beyond the cap
    the transductive signal is noise, and per-question solving is correct.
    """
    parent: dict[str, str] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    import names as names_mod
    q_methods = {i["query_id"]: method_mentions(i["question"]) for i in inputs}
    all_names = {m.upper() for ms in q_methods.values() for m in ms}
    for qid, methods in q_methods.items():
        for m in methods:
            union(f"q:{qid}", f"m:{m.upper()}")
            # link compound names to their parts seen elsewhere in the batch
            for part in names_mod.sub_names(m):
                if part.upper() in all_names and part.upper() != m.upper():
                    union(f"m:{m.upper()}", f"m:{part.upper()}")

    roots = {qid: find(f"q:{qid}") for qid in q_methods}
    oversized = {r for r, n in Counter(roots.values()).items() if n > max_component}
    comp_ids: dict[str, int] = {}
    out = {}
    for qid in q_methods:
        # an oversized component carries no usable signal: key each of its
        # questions on itself so they are solved individually
        key = f"solo:{qid}" if roots[qid] in oversized else roots[qid]
        out[qid] = comp_ids.setdefault(key, len(comp_ids))
    return out


def infer_families(inputs: list[dict]) -> dict[str, str]:
    """Transductive family inference over the whole question batch: a question is
    multi_paper if it's a corpus scan, has a papers/method table schema, or its
    method-mention component spans >= 2 distinct method names (threshold chosen
    on dev; all reported results use 2)."""
    comp = group_questions(inputs)
    comp_methods: dict[int, set] = {}
    for i in inputs:
        ms = {m.upper() for m in method_mentions(i["question"])}
        comp_methods.setdefault(comp[i["query_id"]], set()).update(ms)

    fams = {}
    for i in inputs:
        qid = i["query_id"]
        q = i["question"]
        schema = i.get("table_schema") or []
        names = " ".join(str(c.get("name", "")) for c in schema).lower()
        if ("table" in i.get("answer_types", []) and
                ("paper" in names or "method" in names or "model" in names)):
            fams[qid] = "multi_paper"
        elif is_corpus_scan(q):
            fams[qid] = "multi_paper"
        elif len(comp_methods.get(comp[qid], set())) >= 2:
            fams[qid] = "multi_paper"
        else:
            fams[qid] = "hidden_source_single_paper"
    return fams

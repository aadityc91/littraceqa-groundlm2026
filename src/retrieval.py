"""BM25 + dense retrieval over the metadata pool, with fusion variants.

Sparse: bm25s (Lucene variant) with stopword removal and Snowball stemming,
EXCEPT acronym-like tokens (uppercase runs / digit-bearing / short caps) which
are kept verbatim — stemming method names like 'D-FINE' or 'sCM' would destroy
the pipeline's core query distribution. Documents additionally index
title-initialism alias tokens (e.g. 'tcm' for 'Truncated Consistency Models'),
because papers' acronym self-names usually appear only in the full text.
"""
import re

import numpy as np

import config

_TOKEN = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
_STEMMER = None
_STOP = {"a", "an", "the", "of", "for", "with", "via", "and", "or", "in", "on",
         "to", "by", "is", "are", "as", "at", "from", "we", "our", "this",
         "that", "it", "its", "be", "can", "which", "these", "those"}
_TITLE_STOP = {"a", "an", "the", "of", "for", "with", "via", "and", "in", "on",
               "to", "by", "towards", "toward"}


def _is_acronymish(raw: str) -> bool:
    return (any(c.isdigit() for c in raw)
            or sum(c.isupper() for c in raw) >= 2
            or (raw.isupper() and len(raw) <= 6))


def tokenize(text: str) -> list[str]:
    """Stopword-removed, stemmed tokens; acronym-like tokens kept verbatim
    (lowercased only). Applied identically to documents and queries."""
    global _STEMMER
    if _STEMMER is None:
        import Stemmer
        _STEMMER = Stemmer.Stemmer("english")
    out = []
    for raw in _TOKEN.findall(text):
        low = raw.lower()
        if low in _STOP:
            continue
        if "-" in raw:
            # hyphenated names ('D-FINE', 'DEIM-D-FINE-X'): index the full
            # token, the de-hyphenated concatenation, and the parts, so
            # compounds and spelling variants still meet
            out.append(low)
            out.append(low.replace("-", ""))
            for part in raw.split("-"):
                plow = part.lower()
                if plow and plow not in _STOP:
                    out.append(plow if _is_acronymish(part)
                               else _STEMMER.stemWord(plow))
        else:
            out.append(low if _is_acronymish(raw) else _STEMMER.stemWord(low))
    return out


def initialism_aliases(title_norm: str) -> list[str]:
    """Candidate acronym self-names computed from the title, indexed as alias
    tokens (both stopword-dropping and stopword-keeping variants)."""
    aliases = set()
    for keep_stop in (False, True):
        words = [w for w in re.findall(r"[A-Za-z][\w-]*", title_norm)
                 if keep_stop or w.lower() not in _TITLE_STOP]
        letters = "".join(w[0] for w in words).lower()
        if 2 < len(letters) <= 8:
            aliases.add(letters)
    return sorted(aliases)


def doc_tokens(paper: dict) -> list[str]:
    return tokenize(paper["text"]) + initialism_aliases(paper["title_norm"])


# ---------------- index building (cached) ----------------

_BM25S_DIR = "bm25s_v2"


def build_or_load_bm25(papers: list[dict]):
    import bm25s
    config.CACHE.mkdir(exist_ok=True)
    path = config.CACHE / _BM25S_DIR
    if path.exists():
        return bm25s.BM25.load(str(path))
    bm25 = bm25s.BM25(method="lucene", k1=config.BM25_K1, b=config.BM25_B)
    bm25.index([doc_tokens(p) for p in papers])
    bm25.save(str(path))
    return bm25


def build_or_load_embeddings(papers: list[dict]) -> np.ndarray:
    config.CACHE.mkdir(exist_ok=True)
    path = config.CACHE / f"pool_{config.DENSE_MODEL_KEY}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config.DENSE_MODEL, device="cpu")
    emb = model.encode([p["text"] for p in papers],
                       batch_size=config.DENSE_BATCH_SIZE,
                       show_progress_bar=True,
                       normalize_embeddings=True).astype("float32")
    np.save(path, emb)
    return emb


_QUERY_MODEL = None


def encode_queries(texts: list[str]) -> np.ndarray:
    """Arctic-embed expects its query prompt on the query side only."""
    global _QUERY_MODEL
    if _QUERY_MODEL is None:
        from sentence_transformers import SentenceTransformer
        _QUERY_MODEL = SentenceTransformer(config.DENSE_MODEL, device="cpu")
    kwargs = {}
    if "query" in (getattr(_QUERY_MODEL, "prompts", None) or {}):
        kwargs["prompt_name"] = "query"
    return _QUERY_MODEL.encode(texts, normalize_embeddings=True,
                               **kwargs).astype("float32")


# ---------------- retrieval ----------------
# All retrievers return {paper_id: {"score": float, "rank": int}} truncated to top_k.

def _ranked(scores: np.ndarray, paper_ids: list[str], top_k: int) -> dict[str, dict]:
    order = np.argsort(-scores)[:top_k]
    return {paper_ids[i]: {"score": float(scores[i]), "rank": r}
            for r, i in enumerate(order, start=1)}


def retrieve_bm25(bm25, query: str, paper_ids: list[str],
                  top_k: int = config.TOP_K) -> dict[str, dict]:
    q_tokens = tokenize(query)
    if not q_tokens:
        return {}
    scores = bm25.get_scores(q_tokens)
    return _ranked(np.asarray(scores), paper_ids, top_k)


def retrieve_dense(query_emb: np.ndarray, pool_emb: np.ndarray, paper_ids: list[str],
                   top_k: int = config.TOP_K) -> dict[str, dict]:
    return _ranked(pool_emb @ query_emb, paper_ids, top_k)


# ---------------- fusion ----------------

def _min_max(d: dict[str, float]) -> dict[str, float]:
    if not d:
        return {}
    lo, hi = min(d.values()), max(d.values())
    if hi == lo:
        return {k: 0.5 for k in d}
    return {k: (v - lo) / (hi - lo) for k, v in d.items()}


def _finish(fused: dict[str, float]) -> dict[str, dict]:
    ranked = sorted(fused.items(), key=lambda x: -x[1])
    return {pid: {"score": s, "rank": r} for r, (pid, s) in enumerate(ranked, start=1)}


def rrf(sparse: dict[str, dict], dense: dict[str, dict],
        k: int = config.RRF_K) -> dict[str, dict]:
    fused: dict[str, float] = {}
    for results in (sparse, dense):
        for pid, info in results.items():
            fused[pid] = fused.get(pid, 0.0) + 1.0 / (k + info["rank"])
    return _finish(fused)


def interpolate(sparse: dict[str, dict], dense: dict[str, dict],
                alpha: float) -> dict[str, dict]:
    """Convex combination of min-max-normalized scores; alpha weights dense."""
    ns = _min_max({p: i["score"] for p, i in sparse.items()})
    nd = _min_max({p: i["score"] for p, i in dense.items()})
    # sorted: set iteration order is PYTHONHASHSEED-dependent, and exact score
    # ties are structural at alpha=0.5 (both rank-1 docs normalize to 1.0), so
    # unordered insertion made the tie-broken ranking differ across processes
    fused = {pid: alpha * nd.get(pid, 0.0) + (1 - alpha) * ns.get(pid, 0.0)
             for pid in sorted(set(ns) | set(nd))}
    return _finish(fused)

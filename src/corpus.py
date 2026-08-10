"""Load the paper metadata pool and the question set (dev or test)."""
import json
import re
from pathlib import Path

import config

# Titles in the pool contain broken-word artifacts like "500x C ompressor" /
# "L ong B ench". Rejoin a lone capital with a following lowercase fragment,
# except "A" and "I" which are legitimate standalone words.
_BROKEN_WORD = re.compile(r"\b([B-HJ-Z]) (?=[a-z])")


def normalize_title(title: str) -> str:
    prev = None
    while prev != title:
        prev = title
        title = _BROKEN_WORD.sub(r"\1", title)
    return re.sub(r"\s+", " ", title).strip()


def load_pool() -> list[dict]:
    papers = []
    with config.POOL_PATH.open() as fh:
        for line in fh:
            p = json.loads(line)
            p["title_norm"] = normalize_title(p["title"])
            p["text"] = f"{p['title_norm']}. {p.get('abstract') or ''}"
            papers.append(p)
    return papers


def load_jsonl(path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_questions(inputs_path=None, gold_path=None) -> tuple[list[dict], list[dict]]:
    """Returns (inputs, gold) aligned by query_id.

    Defaults to the 55-question dev split. `gold` is an EMPTY LIST when the
    gold file is missing or does not cover every input query_id — which is the
    released-test-set case, where inputs ship without answers. Callers must
    read empty gold as "scoring unavailable", never as "scored zero"; before
    this returned a KeyError and no runner could process a test file at all.
    """
    inputs = load_jsonl(inputs_path or config.VALIDATION_INPUTS_PATH)
    gold_file = Path(gold_path or config.VALIDATION_PATH)
    if not gold_file.exists():
        return inputs, []
    gold_by_id = {g["query_id"]: g for g in load_jsonl(gold_file)}
    if any(i["query_id"] not in gold_by_id for i in inputs):
        return inputs, []
    return inputs, [gold_by_id[i["query_id"]] for i in inputs]


# Back-compat alias: the dev-only name the runners used before test support.
load_dev = load_questions

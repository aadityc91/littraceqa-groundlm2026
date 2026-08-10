"""Headless LLM calls via the claude CLI, with on-disk response caching.

SANDBOXED (integrity audit finding L1): earlier revisions ran `claude -p`
with the repo as cwd and default tool access; cached transcripts proved the
model read dev gold (validation.jsonl) for at least one frozen answer. Calls
now run with (a) cwd set to a directory containing nothing (text calls) or
exactly one page image (vision calls), (b) an explicit disallow list for every
workspace/agent tool — vision calls re-allow Read scoped to `./page.png` only
(any other path is denied; verified by live probe), (c) a sanitized child
environment (CLAUDE*/MCP_*/ANTHROPIC_BASE_URL stripped) so a parent Claude
session cannot inject host tools, skills, or plugins into the sandbox, and
(d) a pinned model.

Cache keys are sha256(prompt) — prompt changes invalidate cleanly, but a model
change does NOT; bump CACHE_GEN whenever MODEL changes so stale-model reuse is
impossible (the same mechanism that let a contaminated pre-sandbox response
survive into a later run).
"""
import functools
import hashlib
import sys
import time
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import config

MODEL = "claude-sonnet-5"
CACHE_GEN = "g2"  # bump on MODEL / sandbox-policy changes

LLM_CACHE = config.CACHE / "llm"

_TOOLS = ("Read,Write,Edit,Bash,Glob,Grep,WebFetch,WebSearch,Task,Agent,"
          "Skill,Workflow,ToolSearch,SendMessage,PushNotification,CronCreate,"
          "RemoteTrigger,TaskCreate,Monitor,EnterWorktree,TodoWrite,"
          "NotebookEdit,SlashCommand,KillShell,BashOutput,ExitPlanMode")

_EMPTY_SANDBOX = config.CACHE / "sandbox_empty"

_SURROGATE = re.compile(r"[\ud800-\udfff]")

_RETRIES = 4              # total attempts per call
_RETRY_BASE_DELAY = 15    # seconds; quadruples each retry -> 15, 60, 240


def _env() -> dict:
    """Child env with parent-Claude-session vars stripped: a sandbox launched
    from inside a Claude agent session must not inherit its host tools,
    skills, plugins, or API routing."""
    return {k: v for k, v in os.environ.items()
            if not (k.startswith("CLAUDE") or k.startswith("MCP_")
                    or k == "ANTHROPIC_BASE_URL")}


@functools.cache
def cli_version() -> str:
    try:
        out = subprocess.run(["claude", "--version"], capture_output=True,
                             text=True, env=_env(), timeout=15)
        return out.stdout.strip() or "unknown"
    except Exception:  # absent binary must not kill a cache-served run
        return "unknown"


def _cache_path(prompt: str, tag: str):
    # surrogatepass, not the default strict codec: a lone surrogate from the
    # PDF text layer made hashing itself raise, so the call died here — before
    # ask() ever got to strip it. Prompts without surrogates hash identically,
    # so every existing cache entry stays addressable.
    key = hashlib.sha256(prompt.encode("utf-8", "surrogatepass")).hexdigest()[:24]
    return LLM_CACHE / f"{CACHE_GEN}_{tag}_{key}.txt"


def ask(prompt: str, tag: str = "", image: str | None = None) -> str:
    """Run a sandboxed claude call. Text calls execute in an empty directory
    with all tools disallowed. Vision calls (image=<path>) execute in a temp
    directory containing ONLY that image (as page.png) with Read allowed."""
    LLM_CACHE.mkdir(parents=True, exist_ok=True)
    path = _cache_path(prompt, tag)
    if path.exists():
        return path.read_text()
    # Sanitize AFTER the cache key so existing entries stay addressable.
    # Lone surrogates (U+D800-DFFF) reach us from the PDF text layer — PyMuPDF
    # emits them for some mathematical alphanumerics — and subprocess encodes
    # the prompt as UTF-8, which refuses them: "surrogates not allowed". That
    # killed whole-paper evidence calls on maths-heavy papers, and it scales
    # with prompt size, so it only became common once we started sending entire
    # papers rather than four pages.
    prompt = _SURROGATE.sub("", prompt.replace("\x00", ""))

    workdir = None
    try:
        if image:
            workdir = Path(tempfile.mkdtemp(prefix="llm_img_"))
            shutil.copy(image, workdir / "page.png")
            cwd = workdir
            args = ["--allowedTools", "Read(./page.png)",
                    "--disallowedTools", _TOOLS.replace("Read,", "")]
        else:
            _EMPTY_SANDBOX.mkdir(parents=True, exist_ok=True)
            cwd = _EMPTY_SANDBOX
            args = ["--disallowedTools", _TOOLS]

        text, last_err = "", None
        # Retry WITH BACKOFF. Immediate retries are worthless against the
        # failure they most need to survive — a rate/usage limit — and a long
        # unattended run is exactly when that bites: a burst that trips the
        # limit previously burned all attempts in milliseconds and failed the
        # question permanently for that run.
        delay = _RETRY_BASE_DELAY
        for attempt in range(_RETRIES):
            try:
                out = subprocess.run(
                    ["claude", "-p", prompt, "--output-format", "text",
                     "--model", MODEL, "--strict-mcp-config"] + args,
                    capture_output=True, text=True,
                    timeout=600 if image else 300, cwd=cwd, env=_env())
                text = out.stdout.strip()
                if out.returncode == 0 and text:
                    break
                text = ""  # never cache a failed attempt's partial stdout
                last_err = f"claude CLI failed ({out.returncode}): {out.stderr[:300]}"
            except subprocess.TimeoutExpired:
                last_err = f"claude CLI timeout ({600 if image else 300}s)"
            if attempt < _RETRIES - 1:
                print(f"  retry {attempt + 1}/{_RETRIES - 1} in {delay}s "
                      f"[{tag}]: {last_err}", file=sys.stderr)
                time.sleep(delay)
                delay *= 4
        if not text:
            raise RuntimeError(last_err or "claude CLI: empty reply")
        import runlog  # atomic: a killed run must not cache a torn reply
        runlog.atomic_write(path, text)
        return text
    finally:
        if workdir is not None:
            shutil.rmtree(workdir, ignore_errors=True)


def _extract_json(text: str) -> dict | None:
    """First brace that actually starts a JSON object. A greedy `\\{.*\\}`
    anchors on the LaTeX braces that pervade these papers ($AP^{kit}_{3D}$)
    and swallows the real payload. Prefers the first NON-empty dict so prose
    like 'Return {} if none apply' cannot shadow the actual reply."""
    decoder = json.JSONDecoder()
    empty_seen = None
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
            except ValueError:
                continue
            if isinstance(obj, dict):
                if obj:
                    return obj
                if empty_seen is None:
                    empty_seen = obj
    return empty_seen


def ask_json(prompt: str, tag: str = "", image: str | None = None) -> dict:
    full = (prompt
            + "\n\nRespond with ONLY a JSON object, no prose, no code fences.")
    text = ask(full, tag, image=image)
    obj = _extract_json(text)
    if obj is not None:
        return obj
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        import ast  # single-quoted pseudo-JSON happens occasionally
        try:
            obj = ast.literal_eval(m.group(0))
        except (ValueError, SyntaxError):
            obj = None
        if isinstance(obj, dict):
            return obj
    # lenient fallback: a bare option letter is a valid multiple-choice reply
    letter = re.fullmatch(r"[A-Ha-h]", text.strip())
    if letter:
        return {"multiple_choice": {"gold": letter.group(0).upper()}}
    # evict the cached reply: an unparseable response cached as "success"
    # would replay this exact failure on every future run (observed: a cached
    # refusal permanently blanked one question's answer)
    _cache_path(full, tag).unlink(missing_ok=True)
    raise ValueError(f"no JSON in LLM reply (cache entry evicted): {text[:200]}")


def format_candidates(papers_meta: list[dict], max_abs_words: int = 60) -> str:
    lines = []
    for p in papers_meta:
        abstract = " ".join((p.get("abstract") or "").split()[:max_abs_words])
        lines.append(f"- {p['paper_id']} | {p['title_norm']} ({p['venue']} {p['year']})\n"
                     f"  {abstract}")
    return "\n".join(lines)

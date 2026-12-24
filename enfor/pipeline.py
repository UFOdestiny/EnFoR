"""EnFoR end to end: parse every item (k samples), decide each parse with the exact solver, take the majority over the
decided parses, and fall back to the same model's CoT answer when no parse is decided.

The method "converter" replaces the parser by the matched converter (``enfor.converter``) and keeps everything else.

Logs: <ENFOR_OUTPUT>/enfor/<model>/<source>[.<tag>].parse.jsonl (converter: <column>.converter[.<tag>].parse.jsonl) and
<column>.cot.jsonl (resumable); scores: <column>[.converter][.<tag>][.k<k>].eval.json. A tag keeps the parses of
another setting (e.g. a high-effort parse) apart from the default parses; the CoT fallback log is shared.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from enfor import converter, llm
from enfor.env import OUTPUT_DIR
from enfor.tasks import SOURCES, metric, task
from enfor.tasks.common import last_object

RUNS = OUTPUT_DIR / "enfor"
METHODS = ["enfor", "converter"]


def source_of(column: str) -> str:
    return next((s for s, cols in SOURCES.items() if column in cols), column)


def source_items(source: str) -> List[dict]:
    cols = SOURCES.get(source, [source])
    seen, out = set(), []
    for c in cols:
        for x in task(c).items(c):
            if x["key"] not in seen:
                seen.add(x["key"])
                out.append(x)
    return out


def parse_log(column: str, model: str, tag: Optional[str] = None, method: str = "enfor") -> Path:
    stem = source_of(column) if method == "enfor" else f"{column}.{method}"
    return RUNS / model / f"{stem}{'.' + tag if tag else ''}.parse.jsonl"


def cot_log(column: str, model: str) -> Path:
    return RUNS / model / f"{column}.cot.jsonl"


def parse_key(key: str, j: int, k: int) -> str:
    """Log key of parse j of an item: the item key for a single parse, <key>#p<j> for k parses."""
    return key if k == 1 else f"{key}#p{j}"


def run_parser(
    column: str,
    model: str,
    k: int = 1,
    effort: Optional[str] = None,
    max_tokens: Optional[int] = None,
    tag: Optional[str] = None,
    method: str = "enfor",
) -> Path:
    """k parses per item in one sample-major run: parse j of item i has seed j * n + i, so parse 0 has the seed of the
    single parse (``evaluate`` reads the single parse when parse 0 is missing).
    ``effort`` and ``max_tokens`` override the task's reasoning effort (gpt-oss and Claude) and output budget."""
    if method == "converter":
        p = converter.converter_prompt(column, task(column).items(column))
    else:
        p = task(column).parser_prompt(column, source_items(source_of(column)))
    requests = [(parse_key(key, j, k), user) for j in range(k) for key, user in p["requests"]]
    log = parse_log(column, model, tag, method)
    effort, max_tokens = effort or p["effort"], max_tokens or p["max_tokens"]
    llm.generate(model, p["system"], p["prefix"], requests, log, effort=effort, max_tokens=max_tokens)
    return log


def run_cot(column: str, model: str, effort: Optional[str] = None, max_tokens: Optional[int] = None) -> Path:
    X = task(column).items(column)
    p = task(column).cot_prompt(column, X)
    log = cot_log(column, model)
    effort, max_tokens = effort or p["effort"], max_tokens or p["max_tokens"]
    llm.generate(model, p["system"], p["prefix"], p["requests"], log, effort=effort, max_tokens=max_tokens)
    return log


def vote(outs: List[Optional[object]]):
    """Majority over the decided outputs (None = undecided); ties go to the earliest parse among the tied."""
    c = Counter(o for o in outs if o is not None)
    if not c:
        return None
    top = max(c.values())
    return next(o for o in outs if o is not None and c[o] == top)


def eval_path(column: str, model: str, k: int = 1, tag: Optional[str] = None, method: str = "enfor") -> Path:
    stem = column if method == "enfor" else f"{column}.{method}"
    return RUNS / model / f"{stem}{'.' + tag if tag else ''}{'' if k == 1 else f'.k{k}'}.eval.json"


def _record_of(text: str) -> str:
    """A thinking reply that still holds its thought, reduced to its last JSON object (the record); any other reply as
    is. The converter's readers start at its record markers instead."""
    return last_object(text) if text.startswith(llm.THOUGHT) else text


def evaluate(
    column: str, parse_path: Path, cot_path: Optional[Path], k: int = 1, method: str = "enfor"
) -> Dict[str, object]:
    """Scores of one column: ``value`` (the method: solver decision, else the CoT answer), ``value_nofallback`` (solver
    decisions only; undecided items count as wrong), ``value_cot`` (CoT answers alone, if a CoT log is given) and
    ``coverage`` (share of items the solver decides), with the per-item solver decision (None = undecided), CoT answer
    and final answer."""
    t = task(column)
    decide = converter.decide if method == "converter" else t.decide
    X = t.items(column)
    parses = {key: r["text"] for key, r in llm.read_log(parse_path).items()}
    if method == "enfor":
        parses = {key: _record_of(text) for key, text in parses.items()}
    cots = {key: r["text"] for key, r in llm.read_log(cot_path).items()} if cot_path else {}
    decided, cot, final = {}, {}, {}
    for x in X:
        outs = [
            decide(column, parses.get(parse_key(x["key"], j, k), parses.get(x["key"]) if j == 0 else None), x)
            for j in range(k)
        ]
        key = x["key"]
        decided[key] = vote(outs)
        cot[key] = t.read_cot(column, cots.get(key), x)
        final[key] = decided[key] if decided[key] is not None else cot[key]
    return {
        "value": metric(column, X, final),
        "value_nofallback": metric(column, X, decided),
        "value_cot": metric(column, X, cot) if cot_path else None,
        "coverage": sum(v is not None for v in decided.values()) / len(X),
        "n": len(X),
        **(t.extra_scores(column, X, final) if hasattr(t, "extra_scores") else {}),
        "predictions": {
            x["key"]: {"solver": decided[x["key"]], "cot": cot[x["key"]], "final": final[x["key"]]} for x in X
        },
    }


def write_eval(path: Path, result: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n")

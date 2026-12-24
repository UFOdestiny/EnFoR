"""Command line: python -m enfor <command> ...

    python -m enfor list
    python -m enfor check                                   # test-set sizes; gold labels of the template sets
    python -m enfor parse    --column sg_heldout --model gpt-oss-120b [--k 5]
    python -m enfor cot      --column sg_heldout --model gpt-oss-120b [--effort high] [--max-tokens 16000]
    python -m enfor evaluate --column sg_heldout --model gpt-oss-120b [--k 5]
    python -m enfor run      --column sg_heldout --model gpt-oss-120b [--k 5]     # parse + cot + evaluate
    python -m enfor run      --column all --model gpt-oss-120b                     # every column, one engine
    python -m enfor parse    --column sg_heldout --model gpt-oss-120b --effort high --max-tokens 30000 --tag high
    python -m enfor run      --column sg_heldout --model gpt-oss-120b --method converter   # the matched converter

Logs and <column>[.converter][.<tag>][.k<k>].eval.json are written to ENFOR_OUTPUT/enfor/<model>/.
"""

import argparse
import json

from enfor import llm, pipeline
from enfor.tasks import COLUMNS, mixframe, stepgame, task


def main():
    ap = argparse.ArgumentParser(
        prog="python -m enfor", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "command",
        choices=["list", "check", "parse", "cot", "evaluate", "run"],
        help="list: columns; check: test-set sizes and gold labels; parse: parser replies; cot: CoT fallback replies; "
        "evaluate: decide and score the logs; run: parse, cot and evaluate",
    )
    ap.add_argument("--column", help="a column of `list`, several separated by commas, or 'all'")
    ap.add_argument("--model", help="a model of enfor.llm.MODELS, a folder under ENFOR_MODELS, or a Claude model name")
    ap.add_argument(
        "--method",
        choices=pipeline.METHODS,
        default="enfor",
        help="who rotates: the solver (enfor) or the LLM (converter)",
    )
    ap.add_argument("--k", type=int, default=1, help="parses per item; the answer is the majority of decided parses")
    ap.add_argument(
        "--effort",
        choices=["low", "medium", "high"],
        help="reasoning effort for parse/cot (gpt-oss and Claude; high turns on Gemma thinking; default: set per task)",
    )
    ap.add_argument("--max-tokens", type=int, help="output budget for parse/cot (default: set per task)")
    ap.add_argument("--tag", help="name of a separate parse log and eval file, e.g. for a high-effort parse")
    a = ap.parse_args()
    if a.command == "list":
        print("\n".join(COLUMNS))
        return
    if a.command == "check":
        for column in COLUMNS:
            print(f"{column:18s} {len(task(column).items(column)):5d} items")
        for column in ("sg_heldout", "sg_pairs"):
            differ, inconsistent = stepgame.check_gold(column)
            print(
                f"{column}: {differ} gold labels differ from Z3 on the template facts, {inconsistent} stories inconsistent"
            )
        for column in ("mf_template", "mf_pairs"):
            print(
                f"{column}: {mixframe.check_gold(column)} gold labels differ from the solver on the template sentences"
            )
        return
    if not (a.column and a.model):
        ap.error("--column and --model are required")
    columns = list(COLUMNS) if a.column == "all" else a.column.split(",")
    unknown = [c for c in columns if c not in COLUMNS]
    if unknown:
        ap.error(f"unknown column(s): {', '.join(unknown)} (see `python -m enfor list`)")
    for column in columns:  # one process, so a vLLM engine is loaded once per model
        run_column(a, column)


def check_logs(column, parse_log, cot_log, k):
    """Stop when the parses to score do not exist; warn when some are missing or there is no CoT fallback."""
    if not parse_log.exists():
        raise SystemExit(f"no parse log {parse_log}; run `parse` first")
    keys = llm.read_log(parse_log).keys()
    items = task(column).items(column)
    missing = sum(pipeline.parse_key(x["key"], k - 1, k) not in keys for x in items)
    if missing == len(items):
        raise SystemExit(f"{parse_log} holds no k={k} parses for {column}; run `parse --k {k}` first")
    if missing:
        print(f"warning: {missing} of {len(items)} items of {column} lack parse {k} and count as undecided")
    if not cot_log.exists():
        print(f"warning: no CoT log {cot_log}; undecided items count as wrong")


def run_column(a, column):
    parse_log = pipeline.parse_log(column, a.model, a.tag, a.method)
    cot_log = pipeline.cot_log(column, a.model)
    if a.command in ("parse", "run"):
        parse_log = pipeline.run_parser(
            column, a.model, k=a.k, effort=a.effort, max_tokens=a.max_tokens, tag=a.tag, method=a.method
        )
    if a.command in ("cot", "run"):
        cot_log = pipeline.run_cot(column, a.model, effort=a.effort, max_tokens=a.max_tokens)
    if a.command in ("evaluate", "run"):
        check_logs(column, parse_log, cot_log, a.k)
        r = pipeline.evaluate(column, parse_log, cot_log if cot_log.exists() else None, k=a.k, method=a.method)
        r = {"column": column, "model": a.model, "method": a.method, "k": a.k, **({"tag": a.tag} if a.tag else {}), **r}
        out = pipeline.eval_path(column, a.model, a.k, a.tag, a.method)
        pipeline.write_eval(out, r)
        print(json.dumps({key: v for key, v in r.items() if key != "predictions"}))
        print(f"written to {out}")


if __name__ == "__main__":
    main()

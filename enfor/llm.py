"""Chat generation with resumable JSONL logs.

``generate`` sends requests [(key, user text)] with a fixed system prompt and few-shot prefix and appends each reply to
``log`` as {"key", "text", "stop", "usage"}; an interrupted run resumes. Open models run locally with vLLM
(temperature 1.0, seed = request index). Model names starting with ``claude`` go to the Anthropic API, or to Amazon
Bedrock when ``AWS_BEARER_TOKEN_BEDROCK`` is set and ``ANTHROPIC_API_KEY`` is not. The reasoning effort sets gpt-oss's
reasoning effort and Claude's effort; effort "high" turns on Gemma's thinking mode.

``MODELS`` lists the open models of the paper with their Hugging Face checkpoints and engine settings; ``resolve``
maps a model name to a folder of that name under ``ENFOR_MODELS`` if one exists, else to the pinned Hugging Face
checkpoint.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from enfor.env import MODEL_DIRS

CHUNK = 2048
MAX_MODEL_LEN = 40960  # context length of the vLLM engine (high-effort runs use up to 30,000 output tokens)
FINAL = "assistantfinal"  # gpt-oss: the reasoning channel precedes the final answer in the decoded text
THOUGHT_END = "<channel|>"  # Gemma with thinking on: the thought precedes the answer
THOUGHT = "thought\n"  # start of such a reply when the decoder drops the end marker (a special token)
_ENGINES: Dict[str, object] = {}


@dataclass(frozen=True)
class OpenModel:
    repo: str  # Hugging Face checkpoint
    revision: str
    quantization: Optional[str] = None  # vLLM online quantization
    gpu_memory_utilization: float = 0.85
    thinking: bool = False  # effort "high" turns on the chat template's thinking mode


MODELS = {
    "gpt-oss-120b": OpenModel("openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"),
    "Gemma-4-31B": OpenModel(
        "google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", gpu_memory_utilization=0.90, thinking=True
    ),
    "Llama-3.3-70B": OpenModel(
        "meta-llama/Llama-3.3-70B-Instruct",
        "6f6073b423013f6a7d4d9f39144961bfbfbc386b",
        quantization="fp8",
        gpu_memory_utilization=0.90,
    ),
}


def resolve(model: str) -> dict:
    """vLLM engine arguments for ``model``: the first folder <dir>/<model> over the ENFOR_MODELS folders, else the
    registry's pinned Hugging Face checkpoint. Registry settings (quantization, GPU memory share) apply either way;
    a folder that is not in the registry gets the default GPU memory share."""
    spec = MODELS.get(model)
    folder = next((d / model for d in MODEL_DIRS if (d / model).is_dir()), None)
    if folder is not None:
        args = {"model": str(folder)}
    elif spec is not None:
        args = {"model": spec.repo, "revision": spec.revision}
    else:
        raise FileNotFoundError(f"no folder {model!r} under ENFOR_MODELS and {model!r} is not in enfor.llm.MODELS")
    args["gpu_memory_utilization"] = (spec or OpenModel("", "")).gpu_memory_utilization
    if spec is not None and spec.quantization:
        args["quantization"] = spec.quantization
    return args


def read_log(log: Path) -> Dict[str, dict]:
    """key -> record of the finished replies in ``log`` (failed calls are left out, so they are retried)."""
    done: Dict[str, dict] = {}
    if Path(log).exists():
        for line in open(log):
            try:
                r = json.loads(line)
            except ValueError:
                continue  # a line cut by an interrupted write
            if r.get("text") is None and r["key"] in done:
                continue
            done[r["key"]] = r
    return {k: r for k, r in done.items() if r.get("text") is not None}


def _engine(model: str):
    if model not in _ENGINES:
        from vllm import LLM

        _ENGINES[model] = LLM(seed=0, enable_prefix_caching=True, max_model_len=MAX_MODEL_LEN, **resolve(model))
    return _ENGINES[model]


def _template_kwargs(model: str, effort: str) -> dict:
    spec = MODELS.get(model)
    kwargs = {"reasoning_effort": effort}
    if spec is not None and spec.thinking and effort == "high":
        kwargs["enable_thinking"] = True
    return kwargs


def _local(model, system, prefix, todo, log, effort, max_tokens):
    from vllm import SamplingParams

    llm = _engine(model)
    context = [{"role": "system", "content": system}] + list(prefix)
    with open(log, "a") as out:
        for start in range(0, len(todo), CHUNK):
            part = todo[start : start + CHUNK]
            convs = [context + [{"role": "user", "content": u}] for _, (_, u) in part]
            params = [SamplingParams(temperature=1.0, max_tokens=max_tokens, seed=i) for i, _ in part]
            outs = llm.chat(convs, params, use_tqdm=False, chat_template_kwargs=_template_kwargs(model, effort))
            for (_, (key, _)), o in zip(part, outs):
                c = o.outputs[0]
                text = c.text
                for marker in (FINAL, THOUGHT_END):
                    if marker in text:
                        text = text.rsplit(marker, 1)[1]
                out.write(
                    json.dumps(
                        {
                            "key": key,
                            "text": text,
                            "stop": c.finish_reason,
                            "usage": {"output_tokens": len(c.token_ids)},
                        }
                    )
                    + "\n"
                )
            out.flush()


async def _claude(model, system, prefix, todo, log, effort, max_tokens, concurrency=16):
    import anthropic

    if os.environ.get("AWS_BEARER_TOKEN_BEDROCK") and not os.environ.get("ANTHROPIC_API_KEY"):
        # Amazon Bedrock (Messages API endpoint); Bedrock model ids carry the "anthropic." prefix
        client = anthropic.AsyncAnthropicBedrockMantle(
            aws_region=os.environ.get("AWS_REGION", "us-east-1"), max_retries=8, timeout=600.0
        )
        model = f"anthropic.{model}"
    else:
        client = anthropic.AsyncAnthropic(max_retries=8, timeout=300.0)
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()
    with open(log, "a") as out:

        async def one(key: str, user: str):
            async with sem:
                r = await client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    messages=list(prefix) + [{"role": "user", "content": user}],
                    output_config={"effort": effort},
                    **({"system": system} if system else {}),
                )
            text = next((b.text for b in r.content if b.type == "text"), None)
            usage = {"output_tokens": getattr(r.usage, "output_tokens", 0) or 0}
            async with lock:
                out.write(json.dumps({"key": key, "text": text, "stop": r.stop_reason, "usage": usage}) + "\n")
                out.flush()

        res = await asyncio.gather(*(one(k, u) for _, (k, u) in todo), return_exceptions=True)
    failed = [e for e in res if isinstance(e, BaseException)]
    if failed:  # left out of the log, so a rerun retries them
        print(f"{len(failed)} of {len(todo)} requests failed; first: {failed[0]!r}"[:400], flush=True)


def generate(
    model: str,
    system: str,
    prefix: List[dict],
    requests: Sequence[Tuple[str, str]],
    log: Path,
    effort: str = "low",
    max_tokens: int = 4096,
) -> Dict[str, Optional[str]]:
    """key -> reply text for every request (None if it failed)."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    done = read_log(log)
    todo = [(i, r) for i, r in enumerate(requests) if r[0] not in done]
    if todo:
        if model.startswith("claude"):
            asyncio.run(_claude(model, system, prefix, todo, log, effort, max_tokens))
        else:
            _local(model, system, prefix, todo, log, effort, max_tokens)
        done = read_log(log)
    return {k: done[k].get("text") if k in done else None for k, _ in requests}

# EnFoR

Code and data for **Let LLMs Parse, Not Rotate: Deciding Spatial Answerability across Frames of Reference**.

Spatial descriptions state relations in different frames of reference (an object's own front, a viewer, a traveler's
heading, the compass) and often leave out which way an object faces. EnFoR (**En**tailment over **FoR**-preserving
parses) decides whether such a text determines the answer to a question. An LLM only parses: it writes each relation
in the frame the text states it in and converts nothing. A symbolic solver then checks entailment over every completion
of the unstated facings (and, where the benchmark leaves them open, distances) that is consistent with the text, and
returns the entailed answer or *Unknown*.

![EnFoR on the running example](assets/framework.png)

## Method

- **FoR-preserving parsing.** The parser copies each relation with its frame (intrinsic, relative, absolute or
  unspecified) and each facing as written, or `null` when the text gives none. Copying the relation word is the
  correct output, so the LLM never performs a frame conversion.
- **Exact entailment.** The solver makes every unstated facing, unspecified frame and unstated distance a variable,
  encodes each relation as a constraint, and checks each candidate answer for entailment (Z3 for StepGame,
  Route->Survey, SpaceNLI, MixFrame and HumanFrame; exact enumeration or search for FoREST, RoomSpace and maze
  navigation). A viewer convention documented by a benchmark is fixed per corpus. Unstated route distances range over
  a box, and a route answer must hold for every feasible assignment in it (sets of measure zero aside).
- **Inference.** No trained parameters. When the parse cannot be read or the solver leaves the question undecided,
  EnFoR falls back to the same model's chain-of-thought (CoT) answer. *EnFoR + 5-parse vote* samples five parses and
  takes the majority of the solver's decisions.
- **Matched converter.** The control that isolates who rotates: where the text states a facing, the LLM converts the
  relation itself, and EnFoR's solver and fallback do the rest (`--method converter`).

## Contents

- `enfor/`: the pipeline (parser prompts, exact solvers, CoT fallback, scoring) for the fifteen test sets and the two
  sets of minimal pairs, and the matched converter.
- `data/`: the evaluation sets built for the paper: StepGame answerability with its paraphrases and minimal pairs,
  Route->Survey free prose, MixFrame, and HumanFrame with its writer guidelines.
- `scripts/`: one script per experiment, from the download of the public benchmarks to the scores.

## Installation

```bash
pip install -e ".[vllm]"      # open models; add ".[claude]" for Claude models
```

Python >= 3.10. Z3, NumPy, pandas, PyArrow, `datasets` and `huggingface_hub` are installed as dependencies. Install in
editable mode from the repository, since `data/` and the relative paths of `.env` are read from its root.

## Configuration

```bash
cp .env.example .env
```

| Variable | Meaning | Default |
|---|---|---|
| `ENFOR_MODELS` | Folders holding one checkpoint folder per open model, named as in the table below; several folders are separated by `:` and searched in order. A model without a local folder is loaded from its pinned Hugging Face checkpoint. | `resource/models` |
| `ENFOR_DATASETS` | Public benchmarks, filled by `python -m enfor.prepare` | `resource/datasets` |
| `ENFOR_OUTPUT` | Parse and CoT logs, `eval.json` files | `outputs` |
| `ANTHROPIC_API_KEY` | Only for Claude models (Anthropic API) | |
| `AWS_BEARER_TOKEN_BEDROCK`, `AWS_REGION` | Claude models through Amazon Bedrock, used when `ANTHROPIC_API_KEY` is not set | region `us-east-1` |
| `HF_TOKEN` | Only to download gated checkpoints (Llama-3.3-70B) | |

Variables already set in the environment take precedence over `.env`; relative paths are resolved against the
repository root. vLLM's own cache variables (e.g. `VLLM_CACHE_ROOT`) can be set in the same file.

## Data and models

```bash
python -m enfor.prepare       # download the benchmarks at the revisions used in the paper (--root <dir> to override)
python -m enfor check         # test-set sizes; gold labels of the template sets recomputed with Z3
```

| Test set (column) | Source | Items |
|---|---|---|
| StepGame answerability: held-out, paraphrase 1, paraphrase 2, free prose (`sg_heldout`, `sg_para1`, `sg_para2`, `sg_prose`) | `data/stepgame_answerability/` | 1,000 each |
| StepGame minimal pairs (`sg_pairs`) | `data/stepgame_answerability/minimal_pairs.json` | 411 pairs |
| FoREST ambiguous split, stated frame (`forest_amb_f1`, `forest_stated`) | [HLR/FoREST](https://github.com/HLR/FoREST) | 1,000 / 2,000 |
| Route->Survey route-to-map, map-to-route, free prose (`route_rm`, `route_mr`, `route_rm_prose`) | [Route->Survey](https://github.com/zhanghaotong1/EMNLP-2026-perspective-transformation-in-LLMs), `data/route_survey_prose.json` | 1,600 / 1,600 / 1,240 |
| RoomSpace viewer-relative (`roomspace`) | [Fangjun/RoomSpace](https://huggingface.co/datasets/Fangjun/RoomSpace) (SD-100_v1.0) | 954 |
| SpatialEval maze navigation (`spatialeval_maze`) | [MilaWang/SpatialEval](https://huggingface.co/datasets/MilaWang/SpatialEval) (tqa) | 1,000 |
| SpaceNLI (`spacenli`) | [tasksource/SpaceNLI](https://huggingface.co/datasets/tasksource/SpaceNLI) | 1,000 |
| MixFrame template, prose (`mf_template`, `mf_prose`) | `data/mixframe/` | 600 / 537 |
| MixFrame direction-only minimal pairs (`mf_pairs`) | `data/mixframe/pairs.json` | 302 pairs |
| HumanFrame (`humanframe`) | `data/humanframe/` (scenes and writer guidelines) | 200 questions, 150 scenes |

The task modules draw the benchmark samples with fixed seeds (`enfor/tasks/<family>.py`).

| Model (`--model`) | Checkpoint | Role |
|---|---|---|
| `gpt-oss-120b` | `openai/gpt-oss-120b` | Parser and CoT fallback (low reasoning effort; high effort in Appendix D.10) |
| `Gemma-4-31B` | `google/gemma-4-31B-it` | Parser and CoT fallback (thinking on with `--effort high`) |
| `Llama-3.3-70B` | `meta-llama/Llama-3.3-70B-Instruct` (FP8 weights) | Parser and CoT fallback |
| `claude-haiku-5-5` | Anthropic API | Frontier reference: direct answers (high effort) and parser (low effort), Appendix D.11 |

Open models run with vLLM, one engine per model, at temperature 1.0 with the request index as the seed; checkpoint
revisions and engine settings are in `enfor/llm.py` (`MODELS`).

## Running the pipeline

```bash
python -m enfor list                                                  # columns
python -m enfor run --column sg_heldout --model gpt-oss-120b          # parse, CoT fallback, score
python -m enfor run --column all --model gpt-oss-120b                 # every column with one engine
python -m enfor run --column forest_amb_f1 --model gpt-oss-120b --k 5 # EnFoR + 5-parse vote
python -m enfor run --column sg_heldout --model gpt-oss-120b --method converter   # matched converter
```

`parse`, `cot` and `evaluate` run the steps separately; `--effort` and `--max-tokens` override the reasoning effort and
output budget of `parse` and `cot`, and `--tag` keeps the parses of such a setting in a separate log (without a tag,
items already in the default log are not parsed again). Logs go to `ENFOR_OUTPUT/enfor/<model>/` and resume after an
interruption; `evaluate` writes `<column>[.converter][.<tag>][.k<k>].eval.json` with these scores and the per-item
solver decision, CoT answer and final answer:

| Field | Meaning |
|---|---|
| `value` | EnFoR or the matched converter: the solver's decision, else the CoT answer (accuracy; F1 of recognizing questions with several valid answers on `forest_amb_f1`; share of pairs with the exact pattern on `sg_pairs` and `mf_pairs`) |
| `value_exact` | `forest_amb_f1` only: share of questions with exactly the annotated set of answers (second Amb. column of Table 1) |
| `value_nofallback` | Solver decisions only; undecided items count as wrong |
| `value_cot` | CoT answers alone |
| `coverage` | Share of items the solver decides |

The stage scripts run the experiments of the paper (`MODELS="gpt-oss-120b" bash scripts/<stage>.sh` restricts the
models; each script's header lists what it needs and which field gives which number):

| Script | Paper |
|---|---|
| `scripts/prepare_data.sh` | Benchmarks; Table 5 (set sizes) |
| `scripts/main_table.sh` | Tables 1 and 7 (EnFoR, + 5-parse vote; CoT except FoREST Amb.); "- fallback" row of Tables 4 and 8; Table 14 (No fb., Dec.) |
| `scripts/mixed_frames.sh` | Tables 2 and 9 (EnFoR, + 5-parse vote, CoT) |
| `scripts/matched_converter.sh` | Matched converter: Tables 1, 2, 7 and 9; "- FoR parsing" row of Tables 4 and 8; Table 13 (Match.) |
| `scripts/minimal_pairs.sh` | EnFoR and the matched converter on the StepGame minimal pairs (Table 23) and the MixFrame direction-only pairs (Table 24) |
| `scripts/reasoning_effort.sh` | EnFoR and the matched converter at high effort or with thinking (Tables 16 and 17) |
| `scripts/claude_haiku.sh` | Claude Haiku as the parser of EnFoR (Table 20), and answering directly (Table 20: MixFr., HumanFr.) |

| Run | Meaning |
|---|---|
| `run` (`--k 1`) | EnFoR: one parse per item, solver decision, CoT fallback |
| `run --k 5` | EnFoR + 5-parse vote: majority of the decided parses among five (parse 0 has the seed of the single parse) |
| `run --method converter` | Matched converter: the LLM rotates, EnFoR's solver decides, same CoT fallback |
| `value_nofallback` | EnFoR without the CoT fallback ("- fallback"; the EnFoR rows of the minimal-pair tables) |
| `value_cot` | CoT baseline with the same model |
| `parse --effort high --max-tokens 30000 --tag high` | High-effort parse (gpt-oss) or thinking parse (Gemma); with `--method converter`, the same for the matched converter |
| `cot --effort high --max-tokens 16000` with `claude-haiku-5-5` | Claude Haiku answering directly |

## Repository layout

```
enfor/
  tasks/        one module per benchmark family: items, parser prompt, decision, CoT prompt and reader, metric
  solvers/      exact solvers: facings (StepGame, Z3), frames (FoREST), route and route_exact (Route->Survey, Z3),
                room_grid (RoomSpace), maze (SpatialEval), spacenli (SpaceNLI, Z3), directions (MixFrame and HumanFrame, Z3)
  converter.py  the matched converter: its prompts and readers per benchmark family
  pipeline.py   parse -> decide -> vote -> fallback -> score
  llm.py        model registry; vLLM and Claude generation with resumable logs
  prepare.py    benchmark download at pinned revisions
data/           derived evaluation sets (StepGame answerability and minimal pairs, Route->Survey free prose,
                MixFrame, HumanFrame)
scripts/        stage scripts (common.sh holds the shared settings)
assets/         README figure
```

## License

MIT (see `LICENSE`). The benchmarks keep their own licenses.

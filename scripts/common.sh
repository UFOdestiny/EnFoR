#!/usr/bin/env bash
# Shared settings for the stage scripts; source it, do not run it.
# Paths come from .env (ENFOR_MODELS, ENFOR_DATASETS, ENFOR_OUTPUT); see .env.example.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
# Open models of the paper (enfor.llm.MODELS); override with MODELS="gpt-oss-120b" bash scripts/<stage>.sh
read -r -a MODELS <<< "${MODELS:-gpt-oss-120b Gemma-4-31B Llama-3.3-70B}"
CLAUDE="${CLAUDE:-claude-haiku-5-5}"

enfor() { "$PYTHON" -m enfor "$@"; }
log() { echo "[$(date +%H:%M:%S)] $*"; }

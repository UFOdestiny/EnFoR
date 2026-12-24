#!/usr/bin/env bash
# Stage 6: Claude Haiku as a frontier reference (Appendix D.11, Table 20): direct CoT answers at high effort and Haiku
# as the parser of EnFoR at low effort.
#   Needs: ANTHROPIC_API_KEY, or AWS_BEARER_TOKEN_BEDROCK for Amazon Bedrock (in .env or the environment); no GPU.
#   CLAUDE=<model id> overrides the model.
#   Writes: ENFOR_OUTPUT/enfor/$CLAUDE/<column>.eval.json:
#     value             "EnFoR, Haiku parser" on SG Ans., MixFr. and HumanFr. (the high-effort CoT answers are the
#                       fallback); value_nofallback on sg_pairs is its exact-pattern rate (column Pairs)
#     value_cot         Haiku answering directly on mf_template and humanframe, whose CoT prompt states the
#                       conventions. On sg_heldout and sg_pairs, Table 20's direct answers also state the unit-step
#                       convention of Appendix C.3, which the CoT prompt here leaves out.
source "$(dirname "$0")/common.sh"

COLUMNS="sg_heldout,sg_pairs,mf_template,humanframe"
enfor cot --column "$COLUMNS" --model "$CLAUDE" --effort high --max-tokens 16000
enfor parse --column "$COLUMNS" --model "$CLAUDE"
enfor evaluate --column "$COLUMNS" --model "$CLAUDE"

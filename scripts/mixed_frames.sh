#!/usr/bin/env bash
# Stage 2: scenes that mix frames (Tables 2 and 9): MixFrame template and prose, HumanFrame, for each open model.
#   Needs: as main_table.sh (the sets ship in data/mixframe and data/humanframe).
#   Writes: ENFOR_OUTPUT/enfor/<model>/{mf_template,mf_prose,humanframe}{,.k5}.eval.json:
#     value             EnFoR row (k5 file: "+ 5-parse vote" row)
#     value_cot         CoT row
#     value_nofallback  Table 14: column "No fb."; coverage: column "Dec."
source "$(dirname "$0")/common.sh"

COLUMNS="mf_template,mf_prose,humanframe"
for model in "${MODELS[@]}"; do
  log "$model: EnFoR on MixFrame and HumanFrame"
  enfor run --column "$COLUMNS" --model "$model"
  log "$model: EnFoR + 5-parse vote"
  enfor parse --column "$COLUMNS" --model "$model" --k 5
  enfor evaluate --column "$COLUMNS" --model "$model" --k 5
done

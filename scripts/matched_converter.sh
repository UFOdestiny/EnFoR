#!/usr/bin/env bash
# Stage 3: the matched converter on the fifteen test sets, for each open model. It moves one step of EnFoR
# from the solver to the LLM: where the text states a facing, the LLM rotates the relation itself. EnFoR's solver,
# scoring and CoT fallback stay the same (enfor/converter.py).
#   Needs: as main_table.sh; run main_table.sh and mixed_frames.sh first for the CoT logs of the fallback.
#   Writes: ENFOR_OUTPUT/enfor/<model>/<column>.converter.eval.json:
#     value             "Matched converter" row of Tables 1, 2, 7 and 9; "- FoR parsing" row of Tables 4 and 8
#     value_nofallback  Table 13: columns "Match." (means over sets)
source "$(dirname "$0")/common.sh"

COLUMNS="sg_heldout,sg_para1,sg_para2,sg_prose,forest_amb_f1,forest_stated,route_rm,route_mr,route_rm_prose,roomspace,spatialeval_maze,spacenli,mf_template,mf_prose,humanframe"
for model in "${MODELS[@]}"; do
  log "$model: matched converter"
  enfor parse --column "$COLUMNS" --model "$model" --method converter
  enfor evaluate --column "$COLUMNS" --model "$model" --method converter
done

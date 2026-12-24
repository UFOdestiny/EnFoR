#!/usr/bin/env bash
# Stage 1: EnFoR and EnFoR + 5-parse vote on the twelve test sets of Table 1, for each open model.
#   Needs: one GPU per model (vLLM; Llama-3.3-70B runs with FP8 weights) and the benchmarks of prepare_data.sh.
#   Writes: ENFOR_OUTPUT/enfor/<model>/<column>.eval.json (single parse) and <column>.k5.eval.json (vote).
#   Read from each eval.json:
#     value             Tables 1 and 7: EnFoR row; "+ 5-parse vote" row from the k5 file
#     value_cot         CoT row (FoREST Amb. excepted, where that row asks for every valid answer)
#     value_nofallback  Tables 4 and 8: "- fallback" row; Table 14: column "No fb."
#     coverage          Table 14: column "Dec." (share of questions the solver decides)
#   Table 1 averages the three models.
source "$(dirname "$0")/common.sh"

COLUMNS="sg_heldout,sg_para1,sg_para2,sg_prose,forest_amb_f1,forest_stated,route_rm,route_mr,route_rm_prose,roomspace,spatialeval_maze,spacenli"
for model in "${MODELS[@]}"; do
  log "$model: EnFoR (parse, CoT fallback, score)"
  enfor run --column "$COLUMNS" --model "$model"
  log "$model: EnFoR + 5-parse vote"
  enfor parse --column "$COLUMNS" --model "$model" --k 5
  enfor evaluate --column "$COLUMNS" --model "$model" --k 5
done

#!/usr/bin/env bash
# Stage 5: EnFoR and the matched converter at high effort (Appendix D.10, Tables 16 and 17).
#   gpt-oss-120b runs at high reasoning effort and Gemma-4-31B with thinking on (--effort high), with up to 30,000
#   output tokens; the CoT fallback is the default-effort CoT of the earlier stages.
#   Needs: as main_table.sh; run main_table.sh, mixed_frames.sh and minimal_pairs.sh first for the CoT logs.
#   Writes: ENFOR_OUTPUT/enfor/<model>/<column>.high.eval.json (rows "EnFoR, high-effort parse") and
#   <column>.converter.high.eval.json (rows "Matched converter"):
#     value             Table 16; Table 17: columns SG Ans., MixFr. and HumanFr., and the pairs columns of the converter
#     value_nofallback  Table 17: columns SG pairs and MF pairs of EnFoR (share of pairs with the exact pattern)
#   Output tokens are the "usage" fields of the parse logs. The rows "EnFoR, low-effort parse" are the default-effort
#   runs of the earlier stages. On FoREST, Table 16's converter does not write EnFoR's record, so it is not run here.
source "$(dirname "$0")/common.sh"

CORE="sg_heldout,sg_pairs,mf_template,mf_pairs,humanframe"
PUBLIC="route_rm,route_mr,route_rm_prose,roomspace"
HIGH=(--effort high --max-tokens 30000 --tag high)
for model in "${MODELS[@]}"; do
  [[ "$model" == Llama* ]] && continue # no effort setting
  log "$model: EnFoR, high-effort parse"
  enfor parse --column "$CORE,$PUBLIC,forest_amb_f1,forest_stated" --model "$model" "${HIGH[@]}"
  enfor evaluate --column "$CORE,$PUBLIC,forest_amb_f1,forest_stated" --model "$model" --tag high
  log "$model: matched converter, high effort"
  enfor parse --column "$CORE,$PUBLIC" --model "$model" --method converter "${HIGH[@]}"
  enfor evaluate --column "$CORE,$PUBLIC" --model "$model" --method converter --tag high
done

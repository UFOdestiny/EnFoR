#!/usr/bin/env bash
# Stage 4: minimal pairs (Section 4.4): StepGame minimal pairs (Table 23) and MixFrame direction-only minimal pairs
# (Table 24), EnFoR and the matched converter, for each open model.
#   Needs: as main_table.sh (both pair sets ship in data/).
#   Writes: ENFOR_OUTPUT/enfor/<model>/{sg_pairs,mf_pairs}.eval.json. Each value is the share of pairs with the exact
#   pattern (411 StepGame pairs, 302 MixFrame pairs):
#     value_nofallback  EnFoR row, column "Exact" (solver decisions only)
#     value             the same with the CoT fallback
#   and <column>.converter.eval.json, the "Matched converter" rows:
#     value_nofallback  Table 23; value (with the CoT fallback): Table 24
#   The per-item "solver" decisions give the share of pairs with Unknown on both members (Table 23, column "Unk."),
#   and the "usage" fields of the parse log the output tokens (Table 24, column "Tok.").
source "$(dirname "$0")/common.sh"

for model in "${MODELS[@]}"; do
  log "$model: minimal pairs"
  enfor run --column sg_pairs,mf_pairs --model "$model"
  enfor parse --column sg_pairs,mf_pairs --model "$model" --method converter
  enfor evaluate --column sg_pairs,mf_pairs --model "$model" --method converter
done

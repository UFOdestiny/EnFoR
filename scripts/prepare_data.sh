#!/usr/bin/env bash
# Stage 0: download the public benchmarks at the revisions used in the paper and check the test sets (Table 5).
#   Needs: network access (GitHub, Hugging Face). Writes ENFOR_DATASETS/{FoREST,RouteSurvey,RoomSpace,SpatialEval,SpaceNLI}.
#   The derived StepGame, Route->Survey prose, MixFrame and HumanFrame sets ship in data/.
#   Then: `python -m enfor check` prints the size of every test set (minimal pairs: 822 items = 411 pairs; MixFrame
#   pairs: 604 items = 302 pairs; RoomSpace: 954) and recomputes the gold labels of the StepGame held-out set, the
#   minimal pairs and the MixFrame template sets (0 differences and 0 inconsistent stories expected).
source "$(dirname "$0")/common.sh"

log "downloading benchmarks"
"$PYTHON" -m enfor.prepare
log "checking test sets"
enfor check

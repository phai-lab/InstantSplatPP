#!/bin/bash
# Apple Silicon version of run_infer.sh (no CUDA):
#   (1) init_geo.py (MASt3R) on the Mac GPU (MPS)  -> COLMAP cameras + points
#   (2) export to a standard COLMAP folder
#   (3) train the splat with spirula (Vulkan/Metal) -> splat.ply
#       build it from https://github.com/harry7557558/spirula-studio
# InstantSplat++'s own train.py/render.py (CUDA rasterizer, joint pose
# refinement) are skipped.
#
# usage: bash scripts/run_infer_mac.sh <scene_dir> [n_views] [iterations]
#   e.g. bash scripts/run_infer_mac.sh assets/sora/Art 3 1000
# env overrides: PY=<python of the conda env>, SPIRULA=<path to spirula binary>
set -euo pipefail
cd "$(dirname "$0")/.."

SCENE_DIR=$(cd "$1" && pwd)
N_VIEW=${2:-3}
ITERS=${3:-1000}
PY=${PY:-python}  # run inside `conda activate instantsplatPP`
SPIRULA=${SPIRULA:-../spirula-studio/build/spirula}

DATASET=$(basename "$(dirname "$SCENE_DIR")")
SCENE=$(basename "$SCENE_DIR")
MODEL_PATH=output_infer/${DATASET}/${SCENE}/${N_VIEW}_views
mkdir -p "$MODEL_PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=1

echo "[$(date '+%H:%M:%S')] (1) geometry init (MASt3R on MPS)..."
"$PY" -W ignore ./init_geo.py -s "$SCENE_DIR/" -m "$MODEL_PATH" \
  --n_views "$N_VIEW" --focal_avg --co_vis_dsp --conf_aware_ranking --infer_video \
  --device mps > "$MODEL_PATH/01_init_geo.log" 2>&1

echo "[$(date '+%H:%M:%S')] (2) export COLMAP dataset..."
"$PY" scripts/export_colmap.py "$SCENE_DIR" "$N_VIEW" "$MODEL_PATH/colmap"

echo "[$(date '+%H:%M:%S')] (3) train splat with spirula ($ITERS iters)..."
"$SPIRULA" train --data "$MODEL_PATH/colmap" --num-iterations "$ITERS" \
  --output-dir-prefix "$MODEL_PATH" --output-dir-name spirula \
  --keep-viewer-alive 0 > "$MODEL_PATH/02_train_spirula.log" 2>&1 \
  || echo "    (spirula exited non-zero; some builds crash on shutdown after saving)"

PLY=$(ls "$MODEL_PATH"/spirula/step-*/splat.ply 2>/dev/null | tail -1)
[ -n "$PLY" ] || { echo "no splat.ply; see $MODEL_PATH/02_train_spirula.log"; exit 1; }
echo "[$(date '+%H:%M:%S')] done: $PLY"

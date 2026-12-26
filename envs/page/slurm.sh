#!/bin/bash
# PaGE gaze of one session per array task (index into the session list given as argument).
# Resumable: a rerun continues after the last stored chunk. See README.md for the variables.
#SBATCH --job-name=page
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=12:00:00
set -euo pipefail
umask 077  # the clips show identifiable people and the nodes are shared

session=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
test -n "$session"
dataset=ELTE-PPK_StillFace
raw=${STILLFACE_RAW_DIR:-data/DB/$dataset}
processed=${STILLFACE_PROCESSED_DIR:-data/DB_PROCESSED/$dataset}
export PYTHONUNBUFFERED=1

# One environment per node, shared by its tasks; the lock makes the first task build it.
node_dir=/tmp/$USER-stillface-page
mkdir -m 700 "$node_dir" 2>/dev/null || true
if [ -L "$node_dir" ] || [ ! -O "$node_dir" ] || [ "$(stat -c %a "$node_dir")" != 700 ]; then
    echo "$node_dir is not a private folder of $USER" >&2
    exit 1
fi
# Everything on the node's own disk: parallel nodes collide in a cache on the shared storage.
export UV_PROJECT_ENVIRONMENT=$node_dir/env UV_CACHE_DIR=$node_dir/uv HF_HOME=$node_dir/hf
(
    flock 9
    uv sync -q --frozen --project envs/page
) 9>"$node_dir/lock"

work=$(mktemp -d /tmp/page.XXXXXXXXXX)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/ffmpeg" "$work/raw/Sessions/$session/processed"
tar -xf "$STILLFACE_FFMPEG_TAR" -C "$work/ffmpeg" --strip-components=1
export LD_LIBRARY_PATH=$work/ffmpeg/lib
cp "$raw/Sessions/$session/processed/"*.mp4 "$work/raw/Sessions/$session/processed/"

nvidia-smi --query-gpu=name --format=csv,noheader
"$UV_PROJECT_ENVIRONMENT/bin/python" -m stillface.cli \
    --raw-dir "$work/raw" --processed-dir "$processed/video_page" \
    video page --pose-root "$processed/video_native/video" --session-id "$session" "${@:2}"

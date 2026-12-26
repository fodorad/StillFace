#!/bin/bash
# PaGE gaze of one session per array task (index into the session list given as argument).
# Resumable: a rerun continues after the last stored chunk. See README.md for the variables.
#SBATCH --job-name=page
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=12:00:00
set -euo pipefail

session=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
test -n "$session"
dataset=ELTE-PPK_StillFace
raw=${STILLFACE_RAW_DIR:-data/DB/$dataset}
processed=${STILLFACE_PROCESSED_DIR:-data/DB_PROCESSED/$dataset}
export UV_LINK_MODE=copy PYTHONUNBUFFERED=1

# One environment per node, shared by its tasks; the lock makes the first task build it.
export UV_PROJECT_ENVIRONMENT=/tmp/$USER-stillface-page-env
(
    flock 9
    uv sync -q --frozen --project envs/page
) 9>"/tmp/$USER-stillface-page-env.lock"

work=/tmp/$USER-page-$SLURM_JOB_ID
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/ffmpeg" "$work/raw/Sessions/$session/processed"
tar -xf "$STILLFACE_FFMPEG_TAR" -C "$work/ffmpeg" --strip-components=1
export LD_LIBRARY_PATH=$work/ffmpeg/lib
cp "$raw/Sessions/$session/processed/"*.mp4 "$work/raw/Sessions/$session/processed/"

nvidia-smi --query-gpu=name --format=csv,noheader
"$UV_PROJECT_ENVIRONMENT/bin/python" -m stillface.cli \
    --raw-dir "$work/raw" --processed-dir "$processed/video_page" \
    video page --pose-root "$processed/video_native/video" --session-id "$session" "${@:2}"

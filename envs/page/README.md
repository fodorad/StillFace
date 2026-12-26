# PaGE gaze environment

[PaGE](https://github.com/OctopusWen/PaGE) (MIT; its DINOv3 backbone weights are under the
[DINOv3 licence](https://huggingface.co/Octopus1/page-vitb/blob/main/DINOv3_LICENSE.md)) predicts the
gaze target of a head. `stillface video page` runs it on the head boxes of a finished
`stillface video run`, so Gaze-LLE and PaGE see the same frames and heads.

```bash
make page-contract                 # batched output against the official one-image path
make page-run SESSIONS=list.txt    # SLURM array, one session per task, at most PAGE_GPUS=8 at once
```

- **Input:** `DB_PROCESSED/<dataset>/video_native/video` (only read) and the processed clips.
- **Output:** `DB_PROCESSED/<dataset>/video_page/video/sessions/<sid>/`: `raw/page/` holds the per-frame
  records (peak, in/out, masses, heatmap), `derived/page_gaze_native.parquet` the table with one row per
  frame and person. `gaze_x` / `gaze_y` mean nothing where `inout` is low; a missing head has NaN values.
- **Resume:** run the same command again; finished sessions exit at once.
- **Variables of the job:** `STILLFACE_FFMPEG_TAR` (required: shared FFmpeg 8 build for torchcodec),
  `STILLFACE_RAW_DIR`, `STILLFACE_PROCESSED_DIR`. Environment, model and clips live in private folders
  of the node's `/tmp`; the clips are deleted when the task ends.
- **Pins:** `transformers` is the version PaGE was released with. `rtmlib` and `ultralytics` are not run, but
  their versions belong to the identity of the stored head boxes: the run refuses to start if they differ.

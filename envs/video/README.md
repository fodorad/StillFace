# Model environment of the video extraction

One uv project with every model of `stillface video run` (Gaze-LLE, L2CS-Net, YOLO11 faces,
FaceMesh and 6DRepNet360 from exordium; YOLOX and RTMW from rtmlib; Grounding DINO from
transformers; BlinkCNN from blinklinmult). The extraction runs inside it as one process, so
every model is loaded once. The environment lives outside the repository:

```bash
make video-env                     # create / update $STILLFACE_VIDEO_ENV from the lock file
make video-env EXORDIUM_DIR=../exordium   # also install a local exordium checkout (unreleased models)
make video-contract                # every available adapter on a short real clip
make video-run LEVEL=2hz           # detached, resumable run; log in DB_PROCESSED/.../video/logs
make video-status LEVEL=2hz
make video-pause / video-resume
```

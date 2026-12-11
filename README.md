# Custom person and object detector

This project contains two custom PyTorch detectors trained on Windows with an AMD GPU through DirectML. The combined desktop demo uses CPU inference.

| Model | Architecture | Input | Classes |
|---|---|---|---|
| Round 7 person | PersonDetectorV6 | 640 × 352 | Person, animal, object. The demo displays person detections. |
| Round 8 objects | ObjectDetectorV2 | 640 × 352 | Car, bus, truck, motorcycle, bicycle, chair, bench, couch |

## Run the desktop demo

Use Python 3.12 on Windows. Install the dependencies with `python -m pip install -r requirements.txt`. The two inference checkpoints are included in the `project` directory. Their SHA-256 hashes are listed in [the checksum manifest](docs/checkpoints.sha256). From there, run `python presentation_demo_video_r8.py --video="PATH_TO_VIDEO"`. The optional Windows speech integration uses `pywin32`.

## Training and evaluation

`project/train_round7.py` trains the person detector. `project/train_objects_r8.py` trains the object detector. The scripts expect COCO train2017, COCO val2017, and selected Open Images images under the top-level `dataset/` directory. See [training inputs](docs/training.md) for exact filenames. Saved summary metrics and their scoring code are under `project/ml_pipeline/`.

## Earlier experiments

The older V4 and V5 source and logs remain alongside the current models for comparison. Use the Round 7 frozen-test summary and the Round 8 validation summary under `project/ml_pipeline/` to compare the current models.

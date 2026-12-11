"""
r7_dump_test.py  (READ-ONLY for your project: it reads one checkpoint and images)

Round 7, pipeline step 14: the FINAL TEST. Copy of r7_dump_detections.py that reads the 3,000 COCO
TEST pictures (role "test" in splits.csv), fitted into 640x352 like validation. Agreed with the user on
2026-10-16 after Gate C. It runs ONCE: it stops if dets_test_round7_e4.json already exists. It only
writes the boxes; r7_final_test.py scores them once.

Run from : project folder
Command  : ..\\venv\\Scripts\\python.exe .\\ml_pipeline\\r7_dump_test.py
Writes   : ml_pipeline\\dets_test_round7_e4.json
Time     : about 6 minutes
"""
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)
from model_v6 import PersonDetectorV6

IMAGE_SIZE = 320
GRID = 20
CELL = IMAGE_SIZE / GRID
MIN_SCORE = 0.05

MODEL_PATH = os.path.join(PROJECT, "person_detector_round7_v6_epoch4.pth")
TAG = "round7_e4"
if os.path.exists(os.path.join(HERE, f"dets_test_{TAG}.json")):
    print("STOP: the final test boxes already exist (dets_test_round7_e4.json). The test runs only once.")
    sys.exit(1)
IMAGE_W, IMAGE_H, SIZE_UNIT = 640, 352, 320.0
if not os.path.exists(MODEL_PATH):
    print("STOP: checkpoint not found:", MODEL_PATH)
    sys.exit(1)

roles = {}
with open(os.path.join(HERE, "splits.csv"), newline="") as f:
    for row in csv.DictReader(f):
        roles[int(row["image_id"])] = row["role"]

records = []
with open(os.path.join(HERE, "records.jsonl")) as f:
    for line in f:
        if '"split":"val"' not in line:
            continue
        r = json.loads(line)
        if roles[r["image_id"]] == "test":
            records.append(r)
records.sort(key=lambda r: r["image_id"])
if len(records) != 3000:
    print(f"STOP: expected 3000 test images, found {len(records)}.")
    sys.exit(1)

model = PersonDetectorV6(num_boxes=3)
ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
model.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
model.eval()
print("Checkpoint :", os.path.basename(MODEL_PATH), "| epoch", ck.get("epoch", "?") if isinstance(ck, dict) else "?")
print("Images     : 3000 TEST images (final test, once), fitted into 640x352")

t0 = time.time()
out_images = []
for n, r in enumerate(records, start=1):
    path = os.path.join(PROJECT, "..", "dataset", "val2017", r["file_name"])
    pic = Image.open(path).convert("RGB")
    W, H = pic.size
    fit = min(IMAGE_W / W, IMAGE_H / H)
    new_w, new_h = max(1, int(round(W * fit))), max(1, int(round(H * fit)))
    off_x, off_y = (IMAGE_W - new_w) // 2, (IMAGE_H - new_h) // 2
    canvas = Image.new("RGB", (IMAGE_W, IMAGE_H), (128, 128, 128))
    canvas.paste(pic.resize((new_w, new_h), Image.Resampling.BILINEAR), (off_x, off_y))
    x = torch.from_numpy(np.array(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        full = model(x)[0]
    gh, gw = full.shape[1], full.shape[2]
    gy, gx = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
    out = full[0:15].reshape(3, 5, gh, gw)
    kind = torch.softmax(full[15:24].reshape(3, 3, gh, gw), dim=1)          # [slot, kind, y, x]
    something = torch.sigmoid(out[:, 4])
    cx = (gx + out[:, 0]) * CELL
    cy = (gy + out[:, 1]) * CELL
    w = out[:, 2] * SIZE_UNIT
    h = out[:, 3] * SIZE_UNIT
    # model picture -> original picture -> the 320x320 squeeze used by the scoring
    fx, fy = (new_w / W) * W / 320.0, (new_h / H) * H / 320.0
    boxes = torch.stack([
        ((cx - w / 2).clamp(off_x, off_x + new_w) - off_x) / fx, ((cy - h / 2).clamp(off_y, off_y + new_h) - off_y) / fy,
        ((cx + w / 2).clamp(off_x, off_x + new_w) - off_x) / fx, ((cy + h / 2).clamp(off_y, off_y + new_h) - off_y) / fy,
    ], dim=-1).reshape(-1, 4)
    something = something.reshape(-1)
    kind = kind.permute(0, 2, 3, 1).reshape(-1, 3)
    keep = (something >= MIN_SCORE) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    person_score = something * kind[:, 0]
    out_images.append({
        "id": r["image_id"],
        "boxes": [[round(v, 3) for v in b] for b in boxes[keep].tolist()],
        "scores": [round(v, 6) for v in person_score[keep].tolist()],        # person score, used by evalcore.py
        "something": [round(v, 6) for v in something[keep].tolist()],
        "kind": [[round(v, 5) for v in k] for k in kind[keep].tolist()],     # person, animal, object
    })
    if n % 500 == 0 or n == len(records):
        print(f"  {n}/{len(records)} images  ({time.time() - t0:.0f} seconds)")

out_path = os.path.join(HERE, f"dets_test_{TAG}.json")
with open(out_path, "w") as f:
    json.dump({"set": "test", "tag": TAG, "checkpoint": os.path.basename(MODEL_PATH), "min_score": MIN_SCORE,
               "image_size": IMAGE_SIZE, "model_picture": [IMAGE_W, IMAGE_H], "kinds": ["person", "animal", "object"], "images": out_images},
              f, separators=(",", ":"))
print("  saved", out_path)
print("Done. Tell Claude it has finished; nothing needs to be pasted.")

"""
r8_dump_detections.py  (READ-ONLY for your project: it reads checkpoints and pictures)

Round 8. Runs objects models (ObjectDetectorV2) fed the WIDE picture (fitted into 640x352 without squeeze,
grey bars, decoded on 40 x 22 cells of 16 px with box sizes x 320, as street_test_r7.py) on two sets of
pictures and saves every box with its 8 name scores. Boxes are written in the same 320x320 coordinates
as the older files, so the same scoring rules apply. It scores nothing itself. It never opens a test image.
  * the 2,000 COCO validation pictures      -> ml_pipeline\\dets_val_<tag>.json      (skipped if it exists)
  * the 1,000 held-back Open Images pictures -> ml_pipeline\\dets_oival_<tag>.json    (skipped if it exists)
Runs: round 8 epoch 3 (objects_detector_r8_epoch3.pth, tag objects_r8_e3_wide) and, as the baseline,
objects v3 epoch 6 unchanged fed the same wide picture (tag objects_v3_e6_wide).

Run from : project folder
Command  : ..\\venv\\Scripts\\python.exe .\\ml_pipeline\\r8_dump_detections.py
Time     : about 15 to 25 minutes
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
from model_objects_v2 import NAMES, ObjectDetectorV2

IMAGE_SIZE = 320
WIDE_W, WIDE_H, CELL, SIZE_UNIT = 640, 352, 16, 320.0
GW, GH = WIDE_W // CELL, WIDE_H // CELL
MIN_SCORE = 0.05

RUNS = [("objects_detector_r8_epoch3.pth", "objects_r8_e3_wide"), ("objects_detector_v3_epoch6.pth", "objects_v3_e6_wide")]
for ck_name, _ in RUNS:
    if not os.path.exists(os.path.join(PROJECT, ck_name)):
        print("STOP: checkpoint not found:", ck_name)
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
        if roles[r["image_id"]] in ("val_old270", "val_new"):
            records.append(r)
records.sort(key=lambda r: r["image_id"])
assert all(roles[r["image_id"]] != "test" for r in records), "a test image is in the list"
if len(records) != 2000:
    print(f"STOP: expected 2000 validation images, found {len(records)}.")
    sys.exit(1)

oi_records = []
with open(os.path.join(HERE, "r5_oi_records.jsonl")) as f:
    for line in f:
        r = json.loads(line)
        if r["split"] == "oi_val":
            oi_records.append(r)
if len(oi_records) < 900:
    print(f"STOP: expected about 1000 held-back Open Images pictures, found {len(oi_records)}.")
    sys.exit(1)
SETS = {"val": (records, os.path.join(PROJECT, "..", "dataset", "val2017"), "2000 COCO validation pictures (no test image)"),
        "oival": (oi_records, os.path.join(PROJECT, "..", "dataset", "openimages", "images"),
                  f"{len(oi_records)} held-back Open Images pictures (never trained on)")}

gy, gx = torch.meshgrid(torch.arange(GH), torch.arange(GW), indexing="ij")
gx = gx.float().unsqueeze(0)
gy = gy.float().unsqueeze(0)


def run(model, recs, folder):
    t0 = time.time()
    out_images = []
    for n, r in enumerate(recs, start=1):
        pic = Image.open(os.path.join(folder, r["file_name"])).convert("RGB")
        W, H = pic.size
        fit = min(WIDE_W / W, WIDE_H / H)
        new_w, new_h = max(1, int(round(W * fit))), max(1, int(round(H * fit)))
        off_x, off_y = (WIDE_W - new_w) // 2, (WIDE_H - new_h) // 2
        canvas = Image.new("RGB", (WIDE_W, WIDE_H), (128, 128, 128))
        canvas.paste(pic.resize((new_w, new_h), Image.Resampling.BILINEAR), (off_x, off_y))
        x = torch.from_numpy(np.array(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            full = model(x)[0]
        out = full[0:15].reshape(3, 5, GH, GW)
        kind = torch.softmax(full[15:39].reshape(3, 8, GH, GW), dim=1)      # [slot, name, y, x]
        something = torch.sigmoid(out[:, 4])                                     # "a listed thing is here"
        cx = (gx + out[:, 0]) * CELL
        cy = (gy + out[:, 1]) * CELL
        w = out[:, 2] * SIZE_UNIT
        h = out[:, 3] * SIZE_UNIT
        # 640x352 picture -> original picture -> the 320x320 coordinates of the older box files
        tx, ty = IMAGE_SIZE / new_w, IMAGE_SIZE / new_h
        boxes = torch.stack([
            ((cx - w / 2).clamp(off_x, off_x + new_w) - off_x) * tx, ((cy - h / 2).clamp(off_y, off_y + new_h) - off_y) * ty,
            ((cx + w / 2).clamp(off_x, off_x + new_w) - off_x) * tx, ((cy + h / 2).clamp(off_y, off_y + new_h) - off_y) * ty,
        ], dim=-1).reshape(-1, 4)
        something = something.reshape(-1)
        kind = kind.permute(0, 2, 3, 1).reshape(-1, 8)
        keep = (something >= MIN_SCORE) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        out_images.append({
            "id": r["image_id"],
            "boxes": [[round(v, 3) for v in b] for b in boxes[keep].tolist()],
            "something": [round(v, 6) for v in something[keep].tolist()],
            "kind": [[round(v, 4) for v in k] for k in kind[keep].tolist()],
        })
        if n % 500 == 0 or n == len(recs):
            print(f"    {n}/{len(recs)} pictures  ({time.time() - t0:.0f} seconds)", flush=True)
    return out_images


for ck_name, tag in RUNS:
    model = None
    for set_name, (recs, folder, text) in SETS.items():
        out_path = os.path.join(HERE, f"dets_{set_name}_{tag}.json")
        if os.path.exists(out_path):
            print(f"{ck_name}: {os.path.basename(out_path)} already exists, skipped")
            continue
        if model is None:
            model = ObjectDetectorV2(num_boxes=3)
            ck = torch.load(os.path.join(PROJECT, ck_name), map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
            model.eval()
        print(f"{ck_name}: {text}")
        imgs = run(model, recs, folder)
        with open(out_path, "w") as f:
            json.dump({"set": set_name, "tag": tag, "checkpoint": ck_name, "min_score": MIN_SCORE,
                       "image_size": IMAGE_SIZE, "fed": "640x352 fitted", "kinds": NAMES, "images": imgs}, f, separators=(",", ":"))
        print("    saved", os.path.basename(out_path))
print("Done. Tell Claude it has finished; nothing needs to be pasted.")

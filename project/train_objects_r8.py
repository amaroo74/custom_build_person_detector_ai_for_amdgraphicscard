"""
train_objects_r8.py - ML pipeline round 8: the OBJECTS model (ObjectDetectorV2, 8 names: car, bus, truck,
motorcycle, bicycle, chair, bench, couch) with a WIDE picture (640x352, 16:9, no squeeze).

Copy of train_objects_v3.py with the wide-picture rules of train_round7.py. It CONTINUES from your own
objects_detector_v3_epoch6.pth (only read). No existing file is changed. Same network, same labels
(COCO 33,647 pictures with a listed thing + 33,647 without, Open Images 20,000 chair pictures), same loss
weights. What is new (all copied from round 7, which did the same for the person model):
  * the model picture is 640x352 instead of a 320x320 squeeze; the grid is 40 x 22 cells of 16 px
  * a training picture is FITTED (whole picture, no squeeze, grey bars, random position) or FILLED
    (full width, a random 16:9 band), half and half; zoom-out on 50% (0.4 to 1.0); zoom-in 16:9 crop
    on 30% (60 to 100%); a thing cut below 40% of its area becomes an ignored area
  * box width and height stay in units of 320 px (targets_v7.py, loss_v7_localization.py)
  * validation: the 2,000 COCO validation pictures FITTED and centred
  * 3 epochs, peak learning rate 2e-4 (round 7 settings for a continued model)

Run from : PROJECT_ROOT\\project
Commands (one at a time, never two trainings at once):
  ..\\venv\\Scripts\\python.exe .\\train_objects_r8.py --check-data   picture of 6 training samples, no training
  ..\\venv\\Scripts\\python.exe .\\train_objects_r8.py --smoke        300 steps, prints the time estimate, saves nothing
  ..\\venv\\Scripts\\python.exe .\\train_objects_r8.py                the real run
  ..\\venv\\Scripts\\python.exe .\\train_objects_r8.py --resume       continue after an interruption

Files it writes (all new names, nothing is overwritten):
  objects_detector_r8_epoch1.pth ... _epoch3.pth, objects_detector_r8.pth,
  objects_detector_r8_resume.pth, train_objects_r8_log.csv, round8_data_check.jpg
A round 8 file is loaded with ObjectDetectorV2 but must be fed a 640x352 picture and decoded on a
40 x 22 grid with box sizes x 320 (like the round 7 person model).

If background workers cause trouble on Windows, set NUM_WORKERS = 0.
"""
import copy
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from loss_v7_localization import DetectionLossV7Localization
from model_objects_v2 import NAMES as KINDS, ObjectDetectorV2
from targets_v7 import encode_targets_v7

# ============================================================
# Configuration
# ============================================================

IMAGE_W, IMAGE_H = 640, 352
CELL = 16
GRID_W, GRID_H = IMAGE_W // CELL, IMAGE_H // CELL     # 40 x 22
SIZE_UNIT = 320.0                                     # box width/height unit (as in rounds 2 to 6)
CELLS_PER_UNIT = SIZE_UNIT / CELL                     # 20
GREY = 0.5
FILL_SHARE = 0.5          # share of training pictures FILLED (16:9 band cut out) instead of FITTED
ZOOM_OUT_SHARE = 0.5      # share of training pictures made smaller first (0.4 to 1.0)
ZOOM_OUT_MIN = 0.4
ZOOM_IN_SHARE = 0.3       # share of training pictures zoomed in (16:9 crop of 60 to 100%)

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.join(HERE, "ml_pipeline")
TRAIN_IMAGE_DIR = os.path.join(HERE, "..", "dataset", "train2017")
VAL_IMAGE_DIR = os.path.join(HERE, "..", "dataset", "val2017")
OI_IMAGE_DIR = os.path.join(HERE, "..", "dataset", "openimages", "images")

START_FROM = "objects_detector_v3_epoch6.pth"

EPOCHS = 3
BATCH_SIZE = 8
NUM_WORKERS = 3
SEED = 42

PEAK_LR = 2e-4
MIN_LR = 1e-5
WARMUP_STEPS = 300
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 10.0
EMA_DECAY = 0.999

OBJECTNESS_WEIGHT = 1.0
BBOX_WEIGHT = 5.0
POSITIVE_OBJECTNESS_WEIGHT = 5.0
KIND_WEIGHT = 1.0
NK = len(KINDS)                              # 8 names
KIND_CLASS_WEIGHT = [1.0] * NK
EXPECTED_BOXES = [17179, 5316, 7016, 6791, 4740, 25319, 6867, 5711]     # car ... couch, from the pipeline

BEST_PATH = "objects_detector_r8.pth"
EPOCH_PATH = "objects_detector_r8_epoch{}.pth"
RESUME_PATH = "objects_detector_r8_resume.pth"
LOG_PATH = "train_objects_r8_log.csv"

SMOKE_STEPS = 300
KIND_COLORS = [(255, 0, 0), (255, 150, 0), (200, 0, 200), (0, 200, 80), (0, 220, 220),
               (255, 255, 255), (150, 90, 30), (255, 120, 180)]   # car red, bus orange, truck purple, motorcycle green,
                                                                  # bicycle cyan, chair white, bench brown, couch pink


# ============================================================
# Data (module-level only; nothing heavy runs on import,
# because Windows worker processes import this file)
# ============================================================

def load_records():
    """Returns (train_records, val_records).
    A record is (path, width, height, boxes [x1, y1, x2, y2, kind], ignored areas [x1, y1, x2, y2])."""
    roles = {}
    with open(os.path.join(PIPELINE_DIR, "splits.csv"), newline="") as f:
        for row in csv.DictReader(f):
            roles[int(row["image_id"])] = row["role"]

    train, val = [], []
    with open(os.path.join(PIPELINE_DIR, "r4_records.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            role = roles[r["image_id"]]
            if role == "test":
                continue                      # the test set is never read here
            folder = TRAIN_IMAGE_DIR if r["split"] == "train" else VAL_IMAGE_DIR
            record = (os.path.join(folder, r["file_name"]), r["width"], r["height"],
                      [tuple(b) for b in r["boxes"]], [tuple(b) for b in r["ignore"]])
            if role == "train":
                train.append(record)
            elif role in ("val_old270", "val_new"):
                val.append(record)
            else:
                raise ValueError(f"unknown role {role!r}")
    oi_train, oi_val = [], []
    with open(os.path.join(PIPELINE_DIR, "r5_oi_records.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            record = (os.path.join(OI_IMAGE_DIR, r["file_name"]), r["width"], r["height"],
                      [tuple(b) for b in r["boxes"]], [tuple(b) for b in r["ignore"]])
            (oi_train if r["split"] == "oi_train" else oi_val).append(record)
    return train, val, oi_train, oi_val


def place_boxes(boxes, scale, off_x, off_y, drop_small):
    """Boxes [N, 4 or 5] in ORIGINAL picture pixels -> model picture pixels (scale, then shift by
    off_x/off_y), cut to the 640x352 picture. A fifth column (the kind) is carried along.
    drop_small=True : a labelled box must keep 40% of its area, otherwise it is returned
                      separately as an ignored area (it is cut off, not background).
    drop_small=False: ignored areas keep whatever is left."""
    empty = boxes[:0, :4]
    if boxes.shape[0] == 0:
        return boxes, empty
    x1 = boxes[:, 0] * scale + off_x
    y1 = boxes[:, 1] * scale + off_y
    x2 = boxes[:, 2] * scale + off_x
    y2 = boxes[:, 3] * scale + off_y
    area_before = (x2 - x1) * (y2 - y1)
    x1, x2 = x1.clamp(0, IMAGE_W), x2.clamp(0, IMAGE_W)
    y1, y2 = y1.clamp(0, IMAGE_H), y2.clamp(0, IMAGE_H)
    visible = ((x2 - x1) > 2) & ((y2 - y1) > 2)
    moved = torch.stack([x1, y1, x2, y2], dim=1)
    if not drop_small:
        return torch.cat([moved, boxes[:, 4:]], dim=1)[visible], empty
    big = (x2 - x1) * (y2 - y1) >= 0.4 * area_before
    keep = visible & big
    cut = visible & ~big
    return torch.cat([moved, boxes[:, 4:]], dim=1)[keep], moved[cut]


def flip_boxes(boxes):
    if boxes.shape[0] == 0:
        return boxes
    flipped = torch.stack([IMAGE_W - boxes[:, 2], boxes[:, 1], IMAGE_W - boxes[:, 0], boxes[:, 3]], dim=1)
    return torch.cat([flipped, boxes[:, 4:]], dim=1)


def make_picture(path, W, H, boxes, ignore, train):
    """Model picture [3, 352, 640] and its boxes / ignored areas in model pixels.
    Validation: FITTED and centred (nothing cut, grey bars). Training: FITTED at a random place or
    FILLED (16:9 band at a random height), optional zoom-out, zoom-in crop, flip, brightness/contrast."""
    picture = Image.open(path).convert("RGB")
    fit = min(IMAGE_W / W, IMAGE_H / H)
    fill = max(IMAGE_W / W, IMAGE_H / H)
    if not train:
        scale = fit
    else:
        scale = fill if random.random() < FILL_SHARE else fit
        if random.random() < ZOOM_OUT_SHARE:
            scale *= random.uniform(ZOOM_OUT_MIN, 1.0)
    new_w, new_h = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
    if train:
        off_x = random.randint(min(0, IMAGE_W - new_w), max(0, IMAGE_W - new_w))
        off_y = random.randint(min(0, IMAGE_H - new_h), max(0, IMAGE_H - new_h))
    else:
        off_x, off_y = (IMAGE_W - new_w) // 2, (IMAGE_H - new_h) // 2
    canvas = Image.new("RGB", (IMAGE_W, IMAGE_H), (128, 128, 128))
    canvas.paste(picture.resize((new_w, new_h), Image.Resampling.BILINEAR), (off_x, off_y))
    image = torch.from_numpy(np.array(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()

    b = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 5)
    g = torch.tensor(ignore, dtype=torch.float32).reshape(-1, 4)
    sx, sy = new_w / W, new_h / H
    b = torch.cat([b[:, 0:1] * sx / scale, b[:, 1:2] * sy / scale, b[:, 2:3] * sx / scale,
                   b[:, 3:4] * sy / scale, b[:, 4:]], dim=1) if b.shape[0] else b
    b, cut = place_boxes(b, scale, off_x, off_y, drop_small=True)
    g, _ = place_boxes(g, scale, off_x, off_y, drop_small=False)
    g = torch.cat([g, cut], dim=0)
    if train:
        image, b, g = augment(image, b, g)
    return image, b, g


def augment(image, boxes, ignore):
    """Zoom-in crop (a 16:9 window of 60 to 100% of the picture, scaled back to 640x352), flip,
    brightness/contrast. The labelled boxes and the ignored areas follow the picture."""
    if random.random() < ZOOM_IN_SHARE:
        keep = random.uniform(0.6, 1.0)
        cw, ch = int(round(IMAGE_W * keep)), int(round(IMAGE_H * keep))
        x0, y0 = random.randint(0, IMAGE_W - cw), random.randint(0, IMAGE_H - ch)
        image = F.interpolate(image[:, y0:y0 + ch, x0:x0 + cw].unsqueeze(0), size=(IMAGE_H, IMAGE_W),
                              mode="bilinear", align_corners=False).squeeze(0)
        f = IMAGE_W / cw
        boxes, cut = place_boxes(boxes, f, -x0 * f, -y0 * f, drop_small=True)
        ignore, _ = place_boxes(ignore, f, -x0 * f, -y0 * f, drop_small=False)
        ignore = torch.cat([ignore, cut], dim=0)
    if random.random() < 0.5:
        image = image.flip(-1)
        boxes = flip_boxes(boxes)
        ignore = flip_boxes(ignore)
    brightness = random.uniform(0.75, 1.25)
    contrast = random.uniform(0.75, 1.25)
    mean = image.mean()
    image = (((image - mean) * contrast + mean) * brightness).clamp(0.0, 1.0)
    return image.contiguous(), boxes, ignore


class Round8Records(Dataset):

    def __init__(self, records, augment_data):
        self.records = records
        self.augment_data = augment_data

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, W, H, boxes, ignore = self.records[index]
        return make_picture(path, W, H, boxes, ignore, train=self.augment_data)


def ignore_cells(ignore):
    """[GRID_H, GRID_W] bool array: True for a cell whose centre lies inside an ignored area."""
    mask = np.zeros((GRID_H, GRID_W), dtype=bool)
    cx = (np.arange(GRID_W) + 0.5) * CELL
    cy = (np.arange(GRID_H) + 0.5) * CELL
    for x1, y1, x2, y2 in ignore.tolist():
        inside_x = (cx >= x1) & (cx <= x2)
        inside_y = (cy >= y1) & (cy <= y2)
        mask |= inside_y[:, None] & inside_x[None, :]
    return mask


def encode(boxes, ignore, use_ignore):
    """Target [18, GRID_H, GRID_W] from targets_v7.py. With use_ignore, an empty slot in an
    ignored cell gets objectness -1, which the training loss reads as "leave this out"."""
    target = encode_targets_v7(boxes, GRID_W, GRID_H, cell=CELL, size_unit=SIZE_UNIT, num_predictions=3)
    if use_ignore and ignore.shape[0] > 0:
        cells = torch.from_numpy(ignore_cells(ignore))
        parts = []
        for s in range(3):
            obj = target[s * 5 + 4]
            skip = cells & (obj <= 0)
            parts.append(target[s * 5:s * 5 + 4])
            parts.append(torch.where(skip, torch.full_like(obj, -1.0), obj).unsqueeze(0))
        parts.append(target[15:18])
        target = torch.cat(parts, dim=0)
    return target


def collate_train(batch):
    return (torch.stack([b[0] for b in batch]),
            torch.stack([encode(b[1], b[2], use_ignore=True) for b in batch]))


def collate_val(batch):
    return (torch.stack([b[0] for b in batch]),
            torch.stack([encode(b[1], b[2], use_ignore=False) for b in batch]))


def save_data_check(dataset, path):
    """Saves 6 training samples, one colour per name,
    blue = ignored area, yellow dots = cells left out of the objectness loss."""
    def first(test, n):
        return [i for i, r in enumerate(dataset.records) if test(r)][:n]

    kinds = lambda r: {b[4] for b in r[3]}
    wanted = (first(lambda r: 0 in kinds(r), 1) + first(lambda r: 5 in kinds(r) and "openimages" not in r[0], 1)
              + first(lambda r: "openimages" in r[0], 3) + first(lambda r: not r[3] and not r[4], 1))
    tiles = []
    for i in wanted:
        image, boxes, ignore = dataset[i]
        target = encode(boxes, ignore, use_ignore=True)
        array = (image.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        pil = Image.fromarray(array)
        draw = ImageDraw.Draw(pil)
        for x1, y1, x2, y2 in ignore.tolist():
            draw.rectangle([x1, y1, x2, y2], outline=(0, 90, 255), width=1)
        for x1, y1, x2, y2, kind in boxes.tolist():
            draw.rectangle([x1, y1, x2, y2], outline=KIND_COLORS[int(kind)], width=2)
        skipped = (target[4:15:5] < 0).any(dim=0)
        for gy, gx in skipped.nonzero().tolist():
            cx, cy = (gx + 0.5) * CELL, (gy + 0.5) * CELL
            draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(255, 220, 0))
        positive = target[4:15:5] > 0
        per_kind = [int((positive & (target[15:18] == k)).sum()) for k in range(NK)]
        counts = [int((boxes[:, 4] == k).sum()) for k in range(NK)]
        print(f"  sample {i}: boxes per name {counts}, positive slots {per_kind}, "
              f"ignored cells {int(skipped.sum())}")
        tiles.append(pil)
    sheet = Image.new("RGB", (IMAGE_W * 2, IMAGE_H * 3))
    for k, tile in enumerate(tiles):
        sheet.paste(tile, ((k % 2) * IMAGE_W, (k // 2) * IMAGE_H))
    sheet.save(path)
    print("Saved", path)
    print("Check: a box on every car (red), bus (orange), truck (purple), motorcycle (green),")
    print("bicycle (cyan), chair (white), bench (brown), couch (pink). NO box on people.")
    print("Thin blue boxes with yellow dots are tiny listed things and cut-off things that are left out.")
    print("Pictures are 640x352: grey bars at the sides (fitted) or a full-width band (filled).")
    print("The last picture has no box at all.")


# ============================================================
# Loss
# ============================================================

class Round3Loss:
    """Box loss and objectness loss: as in round 2 (a slot with target objectness -1 is left out).
    New: the kind loss, a cross-entropy over person / animal / object for every labelled slot.
    Built with torch.cat and multiplications only (DirectML: no in-place slice assignment),
    and no tensor has more than 5 dimensions."""

    def __init__(self):
        self.base = DetectionLossV7Localization(
            objectness_weight=OBJECTNESS_WEIGHT, bbox_weight=BBOX_WEIGHT,
            positive_objectness_weight=POSITIVE_OBJECTNESS_WEIGHT, cells_per_unit=CELLS_PER_UNIT)

    def __call__(self, predictions, targets):
        b, _, gh, gw = predictions.shape
        dtype = predictions.dtype

        t5 = targets[:, 0:15].reshape(b, 3, 5, gh, gw)
        raw_obj = t5[:, :, 4:5]
        keep = (raw_obj >= 0).to(dtype)
        clean_obj = raw_obj.clamp(min=0.0)
        clean = torch.cat([t5[:, :, 0:4], clean_obj], dim=2).reshape(b, 15, gh, gw)

        box_pred = predictions[:, 0:15]
        _, _, bbox_loss = self.base(box_pred, clean)

        logits = box_pred.reshape(b, 3, 5, gh, gw)[:, :, 4:5]
        weight = 1.0 + (POSITIVE_OBJECTNESS_WEIGHT - 1.0) * (clean_obj > 0).to(dtype)
        objectness_loss = ((F.softplus(logits) - clean_obj * logits) * weight * keep).mean()

        # name: [B, 3 slots, NK names, H, W]
        kind_logits = predictions[:, 15:15 + 3 * NK].reshape(b, 3, NK, gh, gw)
        log_p = F.log_softmax(kind_logits, dim=2)
        kind_target = targets[:, 15:18].reshape(b, 3, 1, gh, gw)
        one_hot = torch.cat([(kind_target == float(k)).to(dtype) for k in range(NK)], dim=2)
        class_weight = torch.cat([one_hot[:, :, k:k + 1] * KIND_CLASS_WEIGHT[k] for k in range(NK)], dim=2)
        positive = (clean_obj > 0).to(dtype)                                   # [B, 3, 1, H, W]
        per_slot = -(one_hot * class_weight * log_p).sum(dim=2, keepdim=True)   # [B, 3, 1, H, W]
        kind_loss = (per_slot * positive).sum() / positive.sum().clamp(min=1.0)

        total = OBJECTNESS_WEIGHT * objectness_loss + BBOX_WEIGHT * bbox_loss + KIND_WEIGHT * kind_loss
        return total, objectness_loss, bbox_loss, kind_loss


# ============================================================
# Validation metrics (CPU)
# ============================================================

_gy, _gx = torch.meshgrid(torch.arange(GRID_H), torch.arange(GRID_W), indexing="ij")
GRID_X = _gx.reshape(1, 1, GRID_H, GRID_W).float()
GRID_Y = _gy.reshape(1, 1, GRID_H, GRID_W).float()


def to_xyxy(v):
    cx = (GRID_X + v[:, :, 0]) * CELL
    cy = (GRID_Y + v[:, :, 1]) * CELL
    w = v[:, :, 2] * SIZE_UNIT
    h = v[:, :, 3] * SIZE_UNIT
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def batch_metrics(pred, target):
    """pred [B, 39, GH, GW], target [B, 18, GH, GW] on the CPU."""
    b = pred.shape[0]
    p5 = pred[:, 0:15].reshape(b, 3, 5, GRID_H, GRID_W)
    t5 = target[:, 0:15].reshape(b, 3, 5, GRID_H, GRID_W)
    mask = t5[:, :, 4] >= 0.999
    prob = torch.sigmoid(p5[:, :, 4])
    pos = prob[mask].numpy()
    neg = prob[t5[:, :, 4] == 0.0].numpy()
    px1, py1, px2, py2 = [a[mask] for a in to_xyxy(p5)]
    tx1, ty1, tx2, ty2 = [a[mask] for a in to_xyxy(t5)]
    iw = (torch.min(px2, tx2) - torch.max(px1, tx1)).clamp(min=0)
    ih = (torch.min(py2, ty2) - torch.max(py1, ty1)).clamp(min=0)
    inter = iw * ih
    union = (px2 - px1) * (py2 - py1) + (tx2 - tx1) * (ty2 - ty1) - inter
    iou = (inter / union.clamp(min=1e-6)).numpy()

    guess = pred[:, 15:15 + 3 * NK].reshape(b, 3, NK, GRID_H, GRID_W).argmax(dim=2)[mask].numpy()
    truth = target[:, 15:18].reshape(b, 3, GRID_H, GRID_W)[mask].numpy().astype(np.int64)
    return pos, neg, iou, guess, truth


def auc_score(pos, neg):
    scores = np.concatenate([pos, neg])
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    r_pos = ranks[:len(pos)].sum()
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return obj


# ============================================================
# Main
# ============================================================

def main():

    global EPOCHS

    check_data = "--check-data" in sys.argv
    smoke = "--smoke" in sys.argv
    resume = "--resume" in sys.argv
    for arg in sys.argv[1:]:
        if arg.startswith("--epochs="):
            EPOCHS = int(arg.split("=", 1)[1])

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # ---------------- data ----------------
    print("Reading the pipeline lists (ml_pipeline\\r4_records.jsonl, r5_oi_records.jsonl, splits.csv)...")
    train_records, val_records, oi_train, oi_val = load_records()
    n_boxes = [sum(sum(1 for b in r[3] if b[4] == k) for r in train_records) for k in range(NK)]
    print(f"All training images: {len(train_records)}")
    print("Training boxes     : " + ", ".join(f"{KINDS[k]} {n_boxes[k]}" for k in range(NK)))
    print(f"Validation images  : {len(val_records)}")
    if len(train_records) != 118287 or len(val_records) != 2000 or n_boxes != EXPECTED_BOXES:
        print("STOP: expected 118287 training images, 2000 validation images and the box counts")
        print(EXPECTED_BOXES, "The lists in ml_pipeline are not the ones made by the pipeline.")
        return
    with_thing = [r for r in train_records if r[3]]
    without = [r for r in train_records if not r[3]]
    train_records = with_thing + random.Random(SEED).sample(without, len(with_thing))
    print(f"Used for training  : {len(train_records)}  ({len(with_thing)} with a listed thing + "
          f"{len(with_thing)} without one)")
    oi_boxes = [sum(sum(1 for b in r[3] if b[4] == k) for r in oi_train) for k in range(NK)]
    print(f"Open Images added  : {len(oi_train)} pictures (held back, never trained on: {len(oi_val)})")
    print("Open Images boxes  : " + ", ".join(f"{KINDS[k]} {oi_boxes[k]}" for k in range(NK)))
    if len(oi_train) < 15000 or len(oi_val) < 900:
        print("STOP: fewer Open Images pictures than expected. Run ml_pipeline\\r5_check_oi_images.py first.")
        return
    train_records = train_records + oi_train
    n_full = len(train_records)
    print(f"Training pictures per epoch: {n_full}")

    if smoke:
        train_records = random.Random(SEED).sample(train_records, (SMOKE_STEPS + 20) * BATCH_SIZE)

    train_dataset = Round8Records(train_records, augment_data=True)
    val_dataset = Round8Records(val_records, augment_data=False)

    if check_data:
        save_data_check(train_dataset, "round8_data_check.jpg")
        return

    if not resume and not smoke:
        existing = [p for p in [BEST_PATH, RESUME_PATH, LOG_PATH, EPOCH_PATH.format(1)] if os.path.exists(p)]
        if existing:
            print("STOP: files from an earlier objects round-8 run exist:", ", ".join(existing))
            print("Add --resume to continue that run, or move those files away to start again.")
            return

    import torch_directml
    device = torch_directml.device(0)
    print("Using device:", device)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        collate_fn=collate_train, drop_last=True,
        persistent_workers=NUM_WORKERS > 0,
        prefetch_factor=4 if NUM_WORKERS > 0 else None)
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_val)

    # ---------------- model: the objects model, continued from your own objects v3 epoch 6 (only read) ----------------
    if not os.path.exists(START_FROM):
        print("STOP: start checkpoint not found:", START_FROM)
        return
    model = ObjectDetectorV2(num_boxes=3)
    ck = torch.load(START_FROM, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
    print("Model            : ObjectDetectorV2, started from", START_FROM, "(the file is only read)")
    model = model.to(device)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    criterion = Round3Loss()

    decay_params, no_decay_params = [], []
    for _, p in model.named_parameters():
        (no_decay_params if p.ndim <= 1 else decay_params).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": WEIGHT_DECAY},
         {"params": no_decay_params, "weight_decay": 0.0}],
        lr=PEAK_LR)

    all_params = list(model.parameters())
    steps_per_epoch = len(train_loader)
    total_steps = EPOCHS * steps_per_epoch

    def lr_at(step):
        if step < WARMUP_STEPS:
            return PEAK_LR * (step + 1) / WARMUP_STEPS
        progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
        return MIN_LR + 0.5 * (PEAK_LR - MIN_LR) * (1 + math.cos(math.pi * progress))

    @torch.no_grad()
    def update_ema():
        for e, m in zip(ema.parameters(), model.parameters()):
            e.mul_(EMA_DECAY).add_(m.detach(), alpha=1.0 - EMA_DECAY)
        for (name, eb), (_, mb) in zip(ema.named_buffers(), model.named_buffers()):
            if name.endswith("num_batches_tracked"):
                continue
            eb.copy_(mb)

    def clip_gradients(max_norm):
        grads = [p.grad for p in all_params if p.grad is not None]
        total_sq = sum((g.detach() ** 2).sum() for g in grads)
        total_norm = float(total_sq.sqrt().item())
        if not math.isfinite(total_norm):
            return total_norm, False
        if total_norm > max_norm:
            scale = max_norm / (total_norm + 1e-6)
            for g in grads:
                g.mul_(scale)
        return total_norm, True

    @torch.no_grad()
    def validate(net, limit=None):
        net.eval()
        total = obj = bbox = kind = 0.0
        pos_all, neg_all, iou_all, guess_all, truth_all = [], [], [], [], []
        n = 0
        for images, targets in val_loader:
            preds = net(images.to(device))
            t, o, bb, kd = criterion(preds, targets.to(device))
            total += t.item()
            obj += o.item()
            bbox += bb.item()
            kind += kd.item()
            pos, neg, iou, guess, truth = batch_metrics(preds.detach().cpu(), targets)
            pos_all.append(pos)
            neg_all.append(neg)
            iou_all.append(iou)
            guess_all.append(guess)
            truth_all.append(truth)
            n += 1
            if limit and n >= limit:
                break
        pos_all = np.concatenate(pos_all)
        neg_all = np.concatenate(neg_all)
        iou_all = np.concatenate(iou_all)
        guess_all = np.concatenate(guess_all)
        truth_all = np.concatenate(truth_all)
        right = [float((guess_all[truth_all == k] == k).mean()) if (truth_all == k).any() else float("nan")
                 for k in range(NK)]
        return {"loss": total / n, "obj": obj / n, "bbox": bbox / n, "kind": kind / n,
                "auc": auc_score(pos_all, neg_all), "iou": float(iou_all.mean()),
                "iou50": float((iou_all >= 0.5).mean()), "kind_right": right}

    def kind_text(right):
        return " | ".join(f"{KINDS[k]} {right[k] * 100:.1f}%" for k in range(NK))

    # ---------------- resume ----------------
    start_epoch = 0
    step = 0
    best_val = float("inf")

    if resume:
        if not os.path.exists(RESUME_PATH):
            print("STOP: --resume was given but", RESUME_PATH, "does not exist.")
            return
        state = torch.load(RESUME_PATH, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"]
        step = state["step"]
        best_val = state["best_val"]
        print(f"Resumed from epoch {start_epoch}, step {step}, best EMA val loss {best_val:.4f}")

    log_fields = ["epoch", "lr", "train_loss", "train_obj", "train_bbox", "train_kind", "grad_norm", "skipped",
                  "val_loss_raw", "val_loss_ema", "val_obj_ema", "val_bbox_ema", "val_kind_ema",
                  "val_auc_ema", "val_iou_ema", "val_iou50_ema",
                  *[f"val_{name}_right" for name in KINDS], "seconds"]
    if not smoke and start_epoch == 0:
        with open(LOG_PATH, "w", newline="") as f:
            csv.writer(f).writerow(log_fields)

    print(f"\nSteps per epoch: {steps_per_epoch} | total steps: {total_steps} | "
          f"peak lr {PEAK_LR:g} | epochs {EPOCHS}")

    if not smoke and start_epoch == 0:
        print("Validation before any training (objects v3 epoch 6 as it is, fed the wide picture)...")
        v0 = validate(ema)
        print(f"  loss {v0['loss']:.4f} | objectness {v0['obj']:.4f} | bbox {v0['bbox']:.4f} | kind {v0['kind']:.4f}")
        print(f"  kind right: {kind_text(v0['kind_right'])}")

    # ---------------- training ----------------
    for epoch in range(start_epoch, EPOCHS):

        epoch_start = time.time()
        model.train()

        sum_total = sum_obj = sum_bbox = sum_kind = sum_gnorm = 0.0
        kind_history = []
        counted = 0
        skipped = 0
        lr = PEAK_LR
        timer_start = None

        for images, targets in train_loader:

            lr = lr_at(step)
            for group in optimizer.param_groups:
                group["lr"] = lr

            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            preds = model(images)
            total, obj, bbox, kind = criterion(preds, targets)

            loss_value = total.item()
            if not math.isfinite(loss_value):
                skipped += 1
                step += 1
                continue

            total.backward()
            gnorm, finite = clip_gradients(GRAD_CLIP)
            if not finite:
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
                step += 1
                continue

            optimizer.step()
            update_ema()

            sum_total += loss_value
            sum_obj += obj.item()
            sum_bbox += bbox.item()
            sum_kind += kind.item()
            if smoke:
                kind_history.append(kind.item())
            sum_gnorm += gnorm
            counted += 1
            step += 1

            if not smoke and counted % 2000 == 0:
                done = counted / steps_per_epoch
                elapsed = time.time() - epoch_start
                print(f"  epoch {epoch + 1}: step {counted}/{steps_per_epoch} | loss {sum_total / counted:.4f} "
                      f"(kind {sum_kind / counted:.4f}) | about {elapsed * (1 - done) / done / 60:.0f} min left "
                      "in this epoch", flush=True)

            if smoke:
                if counted == 10:
                    timer_start = time.time()
                if counted >= SMOKE_STEPS:
                    break

        if smoke:
            per_step = (time.time() - timer_start) / (SMOKE_STEPS - 10)
            full_steps = n_full // BATCH_SIZE
            print(f"\nSMOKE TEST: {SMOKE_STEPS} steps ran, skipped={skipped}")
            print(f"  train loss over the {counted} steps: {sum_total / max(counted, 1):.4f}")
            print(f"  name loss: first 50 steps {np.mean(kind_history[:50]):.4f} -> last 50 steps "
                  f"{np.mean(kind_history[-50:]):.4f} (continued from objects v3, so it starts low; it should not rise)")
            print(f"  seconds per step (with data loading): {per_step:.3f}")
            print(f"  estimated minutes per epoch  : {per_step * full_steps / 60:.1f}")
            print(f"  estimated hours for {EPOCHS} epochs: {per_step * full_steps * EPOCHS / 3600:.1f}")
            val = validate(model, limit=60)
            print(f"  validation path works: loss {val['loss']:.3f}, AUC {val['auc']:.3f}, IoU {val['iou']:.3f}")
            print(f"  kind right (the weights being trained): {kind_text(val['kind_right'])}")
            print("  Some names can still be near 0% after a few hundred steps. The falling name loss is the check.")
            print("  The time estimate is known to be about 2.6 times too high.")
            print("Smoke test finished OK. Nothing was saved.")
            return

        counted = max(counted, 1)
        train_total = sum_total / counted
        train_obj = sum_obj / counted
        train_bbox = sum_bbox / counted
        train_kind = sum_kind / counted
        train_gnorm = sum_gnorm / counted

        val_raw = validate(model)
        val_ema = validate(ema)

        seconds = time.time() - epoch_start
        remaining = seconds * (EPOCHS - epoch - 1) / 60

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]  lr={lr:.2e}  time={seconds / 60:.1f} min  (~{remaining:.0f} min left)")
        print(f"Train Loss: {train_total:.4f} | Objectness: {train_obj:.4f} | BBox: {train_bbox:.4f} | "
              f"Kind: {train_kind:.4f} | grad norm: {train_gnorm:.2f} | skipped: {skipped}")
        print(f"Validation (raw weights): loss {val_raw['loss']:.4f}")
        print(f"Validation (EMA weights): loss {val_ema['loss']:.4f} | objectness {val_ema['obj']:.4f} | "
              f"bbox {val_ema['bbox']:.4f} | kind {val_ema['kind']:.4f}")
        print(f"Validation (EMA) AUC {val_ema['auc']:.3f} | box IoU {val_ema['iou']:.3f} | "
              f"IoU>=0.5 {val_ema['iou50'] * 100:.1f}%")
        print(f"Validation (EMA) kind right: {kind_text(val_ema['kind_right'])}")

        with open(LOG_PATH, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch + 1, f"{lr:.3e}", f"{train_total:.4f}", f"{train_obj:.4f}", f"{train_bbox:.4f}",
                f"{train_kind:.4f}", f"{train_gnorm:.3f}", skipped, f"{val_raw['loss']:.4f}",
                f"{val_ema['loss']:.4f}", f"{val_ema['obj']:.4f}", f"{val_ema['bbox']:.4f}",
                f"{val_ema['kind']:.4f}", f"{val_ema['auc']:.4f}", f"{val_ema['iou']:.4f}",
                f"{val_ema['iou50']:.4f}", *[f"{v:.4f}" for v in val_ema['kind_right']], f"{seconds:.0f}"])

        checkpoint = {
            "model_state_dict": to_cpu(ema.state_dict()),
            "model_class": "ObjectDetectorV2",
            "kinds": KINDS,
            "epoch": epoch + 1,
            "validation_loss": val_ema["loss"],
            "val_auc": val_ema["auc"],
            "val_iou": val_ema["iou"],
            "started_from": START_FROM,
        }
        torch.save(checkpoint, EPOCH_PATH.format(epoch + 1))
        print("Saved", EPOCH_PATH.format(epoch + 1))

        if val_ema["loss"] < best_val:
            best_val = val_ema["loss"]
            torch.save(checkpoint, BEST_PATH)
            print(f"Lowest validation loss so far -> {BEST_PATH}")

        torch.save(
            {"model": to_cpu(model.state_dict()), "ema": to_cpu(ema.state_dict()),
             "optimizer": to_cpu(optimizer.state_dict()), "epoch": epoch + 1, "step": step,
             "best_val": best_val},
            RESUME_PATH)

    print("\nTraining complete.")
    print("Lowest EMA validation loss:", best_val)
    print("Models:", ", ".join(EPOCH_PATH.format(e + 1) for e in range(EPOCHS)), "| log:", LOG_PATH)
    print("Next: tell Claude it has finished.")


if __name__ == "__main__":
    main()

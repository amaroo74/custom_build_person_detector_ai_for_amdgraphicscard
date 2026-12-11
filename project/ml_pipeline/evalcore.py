"""
evalcore.py - scoring rules of the pipeline, in plain numpy (no PyTorch needed).

It scores the box files written by dump_detections.py with exactly the rules of
baseline_val.py: NMS 0.45, optional merge rule, a box is right when IoU >= 0.5 with a
person that is not matched yet (most confident box first), and a wrong box that lies
mostly inside a COCO crowd region is not counted (ignore_crowd=True).
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE_SIZE = 320
NMS_THRESHOLD = 0.45
IOU_THRESHOLD = 0.50


def iou_matrix(a, b):
    """IoU of every box in a [N,4] with every box in b [M,4]."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def nms(boxes, scores, threshold=NMS_THRESHOLD):
    """Greedy NMS like torchvision.ops.nms: returns the kept positions, best score first."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= threshold]
    return np.array(keep, dtype=int)


def merge_contained(boxes, threshold):
    """Same rule as live_demo.py: drop a box when the part it shares with a more confident
    box is at least `threshold` of the smaller of the two."""
    if threshold <= 0:
        return list(range(len(boxes)))
    keep = []
    for i, a in enumerate(boxes):
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        duplicate = False
        for j in keep:
            b = boxes[j]
            iw = min(a[2], b[2]) - max(a[0], b[0])
            ih = min(a[3], b[3]) - max(a[1], b[1])
            if iw <= 0 or ih <= 0:
                continue
            smaller = min(area_a, (b[2] - b[0]) * (b[3] - b[1]))
            if smaller > 0 and iw * ih / smaller >= threshold:
                duplicate = True
                break
        if not duplicate:
            keep.append(i)
    return keep


def in_crowd(box, crowd):
    area = (box[2] - box[0]) * (box[3] - box[1])
    for c in crowd:
        iw = min(box[2], c[2]) - max(box[0], c[0])
        ih = min(box[3], c[3]) - max(box[1], c[1])
        if iw > 0 and ih > 0 and iw * ih >= 0.5 * area:
            return True
    return False


def load_truth(wanted_roles):
    """{image_id: dict} for the images with one of the wanted roles."""
    roles = {}
    with open(os.path.join(HERE, "splits.csv"), newline="") as f:
        for row in csv.DictReader(f):
            roles[int(row["image_id"])] = row["role"]
    truth = {}
    with open(os.path.join(HERE, "records.jsonl")) as f:
        for line in f:
            if '"split":"val"' not in line:
                continue
            r = json.loads(line)
            role = roles[r["image_id"]]
            if role not in wanted_roles:
                continue
            sx, sy = IMAGE_SIZE / r["width"], IMAGE_SIZE / r["height"]
            scale = lambda items: np.array([[x1 * sx, y1 * sy, x2 * sx, y2 * sy] for x1, y1, x2, y2 in items],
                                           dtype=np.float64).reshape(-1, 4)
            truth[r["image_id"]] = {"role": role, "file_name": r["file_name"], "gts": scale(r["boxes"]),
                                    "crowd": scale(r["crowd"]),
                                    "free": not r["boxes"] and not r["crowd"]}
    return truth


def load_dets(path, truth):
    """List of per-image dicts (truth + the model's boxes)."""
    d = json.load(open(path))
    images = []
    for im in d["images"]:
        t = truth[im["id"]]
        images.append({**t, "id": im["id"],
                       "boxes": np.array(im["boxes"], dtype=np.float64).reshape(-1, 4),
                       "scores": np.array(im["scores"], dtype=np.float64)})
    assert len(images) == len(truth), (len(images), len(truth))
    return images


def detections(im, conf, merge):
    """The final boxes of one image, most confident first, each with its verdict:
    'tp' (a person), 'crowd' (inside a crowd region, not counted) or 'fp' (wrong)."""
    m = im["scores"] >= conf
    b, s = im["boxes"][m], im["scores"][m]
    if len(b):
        k = nms(b, s)
        b, s = b[k], s[k]
        if merge > 0:
            k = merge_contained(b.tolist(), merge)
            b, s = b[k], s[k]
    gts = im["gts"]
    matched = np.zeros(len(gts), dtype=bool)
    iou = iou_matrix(b, gts)
    out = []
    for i in range(len(b)):
        best_iou_any = float(iou[i].max()) if len(gts) else 0.0
        verdict = "fp"
        if len(gts):
            row = iou[i].copy()
            row[matched] = -1.0
            best = int(row.argmax())
            if row[best] >= IOU_THRESHOLD:
                matched[best] = True
                verdict = "tp"
        if verdict == "fp" and len(im["crowd"]) and in_crowd(b[i], im["crowd"]):
            verdict = "crowd"
        out.append({"box": b[i], "score": float(s[i]), "verdict": verdict, "best_iou": best_iou_any})
    return out, matched


def evaluate(images, conf, merge, ignore_crowd=True):
    tp = fp = n_gt = crowd_boxes = 0
    found = []                 # (person size, found?)
    false_per_image = {}
    for im in images:
        dets, matched = detections(im, conf, merge)
        n_gt += len(im["gts"])
        wrong = 0
        for d in dets:
            if d["verdict"] == "tp":
                tp += 1
            elif d["verdict"] == "crowd":
                crowd_boxes += 1
                if not ignore_crowd:
                    wrong += 1
            else:
                wrong += 1
        fp += wrong
        false_per_image[im["id"]] = wrong
        for g, hit in zip(im["gts"], matched):
            found.append((max(g[2] - g[0], g[3] - g[1]), bool(hit)))
    fn = n_gt - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1, "found": found,
            "false_per_image": false_per_image, "boxes_in_crowd": crowd_boxes}


def recall_between(found, lo, hi):
    hits = [h for s, h in found if lo <= s < hi]
    return (sum(hits) / len(hits) if hits else 0.0), len(hits)

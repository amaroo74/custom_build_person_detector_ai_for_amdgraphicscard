"""r8_score_val.py - round 8 step 12 (READ-ONLY, numpy only): scores saved box files with the round 4/5 rules
(score = thing x name, NMS 0.45 per name, right = IoU >= 0.5, found = true things of 96 px and up in the 320
picture). Validation: 2,000 COCO pictures; Open Images: 1,000 held-back pictures, chairs. Never reads a test file.
Tags: objects_v3_e6 (squeezed 320), objects_v3_e6_wide and objects_r8_e3_wide (fed 640x352).
Writes r8_val_summary.json."""
import csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import evalcore as E
S = 320
TAGS = ["objects_v3_e6", "objects_v3_e6_wide", "objects_r8_e3_wide"]
roles = {int(r["image_id"]): r["role"] for r in csv.DictReader(open(os.path.join(HERE, "splits.csv")))}
def scaled(r):
    sx, sy = S / r["width"], S / r["height"]
    b = np.array([[x1 * sx, y1 * sy, x2 * sx, y2 * sy, k] for x1, y1, x2, y2, k in r["boxes"]], dtype=float).reshape(-1, 5)
    ig = np.array([[x1 * sx, y1 * sy, x2 * sx, y2 * sy] for x1, y1, x2, y2 in r["ignore"]], dtype=float).reshape(-1, 4)
    return b, ig
truth = {}
for line in open(os.path.join(HERE, "r4_records.jsonl")):
    if '"split":"val"' in line:
        r = json.loads(line)
        if roles[r["image_id"]] in ("val_old270", "val_new"):
            truth[r["image_id"]] = scaled(r)
assert len(truth) == 2000
oitruth = {}
for line in open(os.path.join(HERE, "r5_oi_records.jsonl")):
    r = json.loads(line)
    if r["split"] == "oi_val":
        oitruth[r["image_id"]] = scaled(r)

def load(path):
    d = json.load(open(path))
    return d["kinds"], {im["id"]: (np.array(im["boxes"], dtype=float).reshape(-1, 4), np.array(im["something"], dtype=float),
                       np.array(im["kind"], dtype=float).reshape(-1, len(d["kinds"]))) for im in d["images"]}

def sweep(truth, dets, NAMES, T, only=None):
    c = {n: {"right": 0, "misnamed": 0, "near": 0, "ignored": 0, "wrong": 0, "n96": 0, "found96": 0, "n_all": 0, "found_all": 0} for n in NAMES}
    for i, (gt, ig) in truth.items():
        boxes, some, kp = dets[i]
        for k, name in enumerate(NAMES):
            if only is not None and k != only:
                continue
            g = gt[gt[:, 4] == k][:, :4]; other = gt[gt[:, 4] != k]
            score = some * kp[:, k]; m = score >= T
            b, s = boxes[m], score[m]
            if len(b):
                keep = E.nms(b, s); b, s = b[keep], s[keep]
            matched = np.zeros(len(g), dtype=bool)
            iou = E.iou_matrix(b, g); iou_o = E.iou_matrix(b, other[:, :4])
            for j in range(len(b)):
                v = "wrong"
                if len(g):
                    row = iou[j].copy(); row[matched] = -1.0; best = int(row.argmax())
                    if row[best] >= 0.5:
                        matched[best] = True; v = "right"
                if v != "right" and len(other) and iou_o[j].max() >= 0.5: v = "misnamed"
                elif v != "right" and len(g) and iou[j].max() >= 0.1: v = "near"
                elif v != "right" and len(ig) and E.in_crowd(b[j], ig): v = "ignored"
                c[name][v] += 1
            for gg, hit in zip(g, matched):
                c[name]["n_all"] += 1; c[name]["found_all"] += bool(hit)
                if max(gg[2] - gg[0], gg[3] - gg[1]) >= 96:
                    c[name]["n96"] += 1; c[name]["found96"] += bool(hit)
    tot = {k: sum(c[n][k] for n in NAMES) for k in c[NAMES[0]]}
    c["ALL"] = tot
    for v in c.values():
        cnt = v["right"] + v["misnamed"] + v["near"] + v["wrong"]
        v["boxes"] = cnt
        v["right_pct"] = round(100 * v["right"] / cnt, 1) if cnt else None
        v["found96_pct"] = round(100 * v["found96"] / v["n96"], 1) if v["n96"] else None
        v["found_all_pct"] = round(100 * v["found_all"] / v["n_all"], 1) if v["n_all"] else None
    return c

out = {}
for tag in TAGS:
    NAMES, dets = load(os.path.join(HERE, f"dets_val_{tag}.json"))
    assert set(dets) == set(truth)
    out[tag] = {"val": {f"{T:.2f}": sweep(truth, dets, NAMES, T) for T in (0.70, 0.80)}}
    _, od = load(os.path.join(HERE, f"dets_oival_{tag}.json"))
    out[tag]["oi_chair"] = {f"{T:.2f}": sweep(oitruth, od, NAMES, T, only=5)["chair"] for T in (0.70, 0.80)}
json.dump(out, open(os.path.join(HERE, "r8_val_summary.json"), "w"), indent=1)
for T in ("0.80", "0.70"):
    print(f"\n=== threshold {T}: big things found % (96 px+) / boxes right % ===")
    print(f"{'name':11s}" + "".join(f"{t:>26s}" for t in TAGS))
    for n in NAMES + ["ALL"]:
        print(f"{n:11s}" + "".join(f"{str(out[t]['val'][T][n]['found96_pct']):>12s} / {str(out[t]['val'][T][n]['right_pct']):>6s} ({out[t]['val'][T][n]['boxes']:>4d})" for t in TAGS))
    print(f"{'OI chairs':11s}" + "".join(f"{str(out[t]['oi_chair'][T]['found96_pct']):>12s} / {str(out[t]['oi_chair'][T]['right_pct']):>6s} ({out[t]['oi_chair'][T]['boxes']:>4d})" for t in TAGS))
    a = {t: out[t]['val'][T]['ALL'] for t in TAGS}
    print("all things found % (any size):", {t: a[t]['found_all_pct'] for t in TAGS})

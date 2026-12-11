"""
targets_v7.py - label encoder for the WIDE picture (round 7). Same rules as targets_v6.py
(central region of positive cells, at most 3 boxes per cell, persons first, then animals,
then objects), on a grid that need not be square:
    boxes: [N, 5] = x1, y1, x2, y2, kind (pixels of the model picture)
    cell  : 16 px; grid_w x grid_h cells (40 x 22 for 640x352)
    x, y  : centre relative to the cell, as before
    w, h  : box size in units of SIZE_UNIT = 320 px in BOTH directions, as the round 6 model
            learned it, so a round 6 checkpoint is a working start
Target layout: [18, grid_h, grid_w] (same channels as targets_v6.py).
With grid 20 x 20, cell 16 and SIZE_UNIT 320 it gives exactly the targets_v6.py result.
targets_v6.py is not changed.
"""
import numpy as np
import torch

CELL = 16
SIZE_UNIT = 320.0
NUM_PREDICTIONS = 3
REGION = 0.25
MAX_RADIUS = 2


def encode_targets_v7(boxes, grid_w, grid_h, cell=CELL, size_unit=SIZE_UNIT,
                      num_predictions=NUM_PREDICTIONS, region=REGION, max_radius=MAX_RADIUS):
    target = np.zeros((num_predictions * 5 + num_predictions, grid_h, grid_w), dtype=np.float32)
    counts = np.zeros((grid_h, grid_w), dtype=np.int64)

    if hasattr(boxes, "tolist"):
        boxes = boxes.tolist()
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
    boxes = boxes[np.argsort(boxes[:, 4], kind="stable")]          # persons, then animals, then objects

    infos = []
    for x1, y1, x2, y2, kind in boxes:
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        w, h = x2 - x1, y2 - y1
        gx0 = min(max(int(cx / cell), 0), grid_w - 1)
        gy0 = min(max(int(cy / cell), 0), grid_h - 1)
        infos.append((cx, cy, w, h, gx0, gy0, kind))

    def write(info, gx, gy):
        cx, cy, w, h, _, _, kind = info
        slot = int(counts[gy, gx])
        if slot >= num_predictions:
            return False
        counts[gy, gx] += 1
        ch = slot * 5
        target[ch + 0, gy, gx] = cx / cell - gx
        target[ch + 1, gy, gx] = cy / cell - gy
        target[ch + 2, gy, gx] = w / size_unit
        target[ch + 3, gy, gx] = h / size_unit
        target[ch + 4, gy, gx] = 1.0
        target[num_predictions * 5 + slot, gy, gx] = kind
        return True

    for info in infos:                                   # pass 1: own centre cell
        write(info, info[4], info[5])
    for info in infos:                                   # pass 2: neighbours in the central region
        cx, cy, w, h, gx0, gy0, _ = info
        rx = min(max_radius, int(region * w / cell))
        ry = min(max_radius, int(region * h / cell))
        for dy in range(-ry, ry + 1):
            for dx in range(-rx, rx + 1):
                if dx == 0 and dy == 0:
                    continue
                gx, gy = gx0 + dx, gy0 + dy
                if 0 <= gx < grid_w and 0 <= gy < grid_h:
                    write(info, gx, gy)
    return torch.from_numpy(target)


if __name__ == "__main__":
    from targets_v6 import encode_targets_v6
    rng = np.random.default_rng(0)
    same = True
    for _ in range(200):
        n = int(rng.integers(0, 8))
        xy = rng.uniform(0, 300, size=(n, 2)); wh = rng.uniform(2, 200, size=(n, 2))
        b = np.concatenate([xy, np.minimum(xy + wh, 320), rng.integers(0, 3, size=(n, 1))], 1)
        same &= bool(torch.equal(encode_targets_v7(torch.tensor(b), 20, 20), encode_targets_v6(torch.tensor(b))))
    print("20x20 grid equals targets_v6 on 200 random pictures:", same)
    t = encode_targets_v7(torch.tensor([[600.0, 300.0, 632.0, 350.0, 0.0]]), 40, 22)
    print("wide shape:", tuple(t.shape), "(expected (18, 22, 40)); person at the bottom-right cell:",
          float(t[4, 20, 38]), "w, h in 320 units:", round(float(t[2, 20, 38]), 4), round(float(t[3, 20, 38]), 4))

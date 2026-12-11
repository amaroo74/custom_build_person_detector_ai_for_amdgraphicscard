"""
combined_demo_fast_r7.py  (copy of combined_demo_fast_r6.py with the ROUND 7 person model; READ-ONLY for your project:
it only reads two checkpoints)

The only change from combined_demo_fast_r6.py: the person model is person_detector_round7_v6_epoch4.pth and sees
the camera frame the round 7 way, fitted into 640x352 WITHOUT squeeze (grey bars where the frame does not fill it;
a 4:3 webcam frame gets grey bars at the sides), grid 40 x 22, box sizes x 320 px. This is the same code as
street_test_r7.py. The objects model is unchanged (objects_detector_v3_epoch6.pth, squeezed 320x320), and so are
the thresholds, the "object inside a person box is removed" rule, the keys and the drawing.

Run from : PROJECT_ROOT\\project
Commands :
  ..\\venv\\Scripts\\python.exe .\\combined_demo_fast_r7.py --mirror           laptop webcam facing you
  ..\\venv\\Scripts\\python.exe .\\combined_demo_fast_r7.py                    camera facing forward
  ..\\venv\\Scripts\\python.exe .\\combined_demo_fast_r7.py --image=FILE       one picture
  ..\\venv\\Scripts\\python.exe .\\combined_demo_fast_r7.py --video=FILE       a video file

Other options:
  --person-conf=0.80   threshold for person boxes (round 7 at 0.80: 4.0 false boxes per 100 person-free pictures)
  --object-conf=0.80   threshold for object boxes
  --cover=0.60         share of an object box inside a person box that removes it (0 = rule off)
  --every=3            run the objects model on every 3rd frame only (1 = every frame)
  --camera=1           another camera

Keys: q or Esc = quit | + / - = object threshold | s = save picture as combined_demo_fast_r7_shot_N.jpg
Both models run on the CPU.
"""
import os
import sys
import time

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image

from model_objects_v2 import NAMES, ObjectDetectorV2
from model_v6 import PersonDetectorV6

IMAGE_SIZE = 320
GRID = 20
CELL = IMAGE_SIZE / GRID
NMS_THRESHOLD = 0.45
PERSON_MERGE = 0.60
PERSON_COLOR = (0, 220, 0)           # BGR green
NAME_COLORS = [(0, 0, 255), (0, 150, 255), (200, 0, 200), (80, 200, 0), (220, 220, 0),
               (255, 255, 255), (30, 90, 150), (180, 120, 255)]
PERSON_MODEL = "person_detector_round7_v6_epoch4.pth"
WIDE_W, WIDE_H, SIZE_UNIT = 640, 352, 320.0
OBJECT_MODEL = "objects_detector_v3_epoch6.pth"


def option(name, default=None):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


person_conf = float(option("person-conf", "0.80"))
object_conf = float(option("object-conf", "0.80"))
cover = float(option("cover", "0.60"))
every = max(1, int(option("every", "3")))          # run the objects model on every Nth frame
image_path = option("image")
video_path = option("video")
camera_index = int(option("camera", "0"))
mirror = "--mirror" in sys.argv
show_window = "--no-window" not in sys.argv

for path in (PERSON_MODEL, OBJECT_MODEL):
    if not os.path.exists(path):
        print("Checkpoint not found:", path)
        sys.exit(1)


def load(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
    return model.eval()


person_model = load(PersonDetectorV6(num_boxes=3), PERSON_MODEL)
object_model = load(ObjectDetectorV2(num_boxes=3), OBJECT_MODEL)

print("Person model :", PERSON_MODEL, "| threshold", person_conf)
print("Objects model:", OBJECT_MODEL, "| threshold", object_conf)
print("Objects model: runs on every", every, "frame(s)")
print("Rule         :", f"object box removed when at least {cover:.0%} of it is inside a person box" if cover > 0 else "off")

gy, gx = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
gx = gx.float().unsqueeze(0)
gy = gy.float().unsqueeze(0)


def decode(full):
    out = full[0:15].reshape(3, 5, GRID, GRID)
    something = torch.sigmoid(out[:, 4]).reshape(-1)
    cx = (gx + out[:, 0]) * CELL
    cy = (gy + out[:, 1]) * CELL
    w = out[:, 2] * IMAGE_SIZE
    h = out[:, 3] * IMAGE_SIZE
    boxes = torch.stack([(cx - w / 2).clamp(0, IMAGE_SIZE), (cy - h / 2).clamp(0, IMAGE_SIZE),
                         (cx + w / 2).clamp(0, IMAGE_SIZE), (cy + h / 2).clamp(0, IMAGE_SIZE)], dim=-1).reshape(-1, 4)
    return boxes, something


def merge_contained(boxes, threshold):
    """Same rule as live_demo.py for person boxes."""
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


def pick(boxes, score, threshold):
    keep = (score >= threshold) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    b, s = boxes[keep], score[keep]
    if len(b) == 0:
        return []
    idx = torchvision.ops.nms(b, s, NMS_THRESHOLD).tolist()
    return [(b[i].tolist(), float(s[i])) for i in idx]


def inside_share(obj, person):
    iw = min(obj[2], person[2]) - max(obj[0], person[0])
    ih = min(obj[3], person[3]) - max(obj[1], person[1])
    area = (obj[2] - obj[0]) * (obj[3] - obj[1])
    if iw <= 0 or ih <= 0 or area <= 0:
        return 0.0
    return iw * ih / area


_last_objects = []          # object boxes from the last frame the objects model ran on


def detect(frame_bgr, run_objects=True):
    """Returns (persons, objects, removed); every box in 320x320 coordinates.
    The person model runs on every frame. The objects model runs only when run_objects is True;
    otherwise its boxes from the last run are reused (things like chairs and cars move slowly)."""
    global _last_objects
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]
    small = Image.fromarray(rgb).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.asarray(small, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    # person model: the frame fitted into 640x352, no squeeze
    fit = min(WIDE_W / W, WIDE_H / H)
    new_w, new_h = max(1, int(round(W * fit))), max(1, int(round(H * fit)))
    off_x, off_y = (WIDE_W - new_w) // 2, (WIDE_H - new_h) // 2
    canvas = Image.new("RGB", (WIDE_W, WIDE_H), (128, 128, 128))
    canvas.paste(Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.BILINEAR), (off_x, off_y))
    xw = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        pf = person_model(xw)[0]
        of = object_model(x)[0] if run_objects else None

    gh, gw = pf.shape[1], pf.shape[2]
    wy, wx = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
    out = pf[0:15].reshape(3, 5, gh, gw)
    cx = (wx + out[:, 0]) * CELL
    cy = (wy + out[:, 1]) * CELL
    w = out[:, 2] * SIZE_UNIT
    h = out[:, 3] * SIZE_UNIT
    # 640x352 picture -> frame -> the 320x320 frame coordinates used for drawing
    to320x, to320y = (IMAGE_SIZE / new_w), (IMAGE_SIZE / new_h)
    boxes = torch.stack([((cx - w / 2).clamp(off_x, off_x + new_w) - off_x) * to320x,
                         ((cy - h / 2).clamp(off_y, off_y + new_h) - off_y) * to320y,
                         ((cx + w / 2).clamp(off_x, off_x + new_w) - off_x) * to320x,
                         ((cy + h / 2).clamp(off_y, off_y + new_h) - off_y) * to320y], dim=-1).reshape(-1, 4)
    something = torch.sigmoid(out[:, 4]).reshape(-1)
    kind = torch.softmax(pf[15:24].reshape(3, 3, gh, gw), dim=1).permute(0, 2, 3, 1).reshape(-1, 3)
    persons = pick(boxes, something * kind[:, 0], person_conf)
    if persons and PERSON_MERGE > 0:
        keep = merge_contained([b for b, _ in persons], PERSON_MERGE)
        persons = [persons[k] for k in keep]

    if of is not None:
        boxes, something = decode(of)
        names = torch.softmax(of[15:15 + 3 * len(NAMES)].reshape(3, len(NAMES), GRID, GRID), dim=1)
        names = names.permute(0, 2, 3, 1).reshape(-1, len(NAMES))
        _last_objects = [(b, s, k) for k in range(len(NAMES)) for b, s in pick(boxes, something * names[:, k], object_conf)]
    objects, removed = [], []
    for b, s, k in _last_objects:
        share = max((inside_share(b, p) for p, _ in persons), default=0.0)
        (removed if cover > 0 and share >= cover else objects).append((b, s, k))
    return persons, objects, removed


def draw(frame, persons, objects, removed, fps=None):
    H, W = frame.shape[:2]
    sx, sy = W / IMAGE_SIZE, H / IMAGE_SIZE
    to_px = lambda b: (int(b[0] * sx), int(b[1] * sy), int(b[2] * sx), int(b[3] * sy))

    def label(x1, y1, text, color):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = y1 - 6 if y1 - th - 10 > 28 else max(y1, 28) + th + 8
        cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 6, ty + 4), color, -1)
        cv2.putText(frame, text, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    for b, s, k in removed:
        x1, y1, x2, y2 = to_px(b)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (150, 150, 150), 1)
        cv2.putText(frame, f"removed {NAMES[k]} {s:.2f}", (x1 + 3, y2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (150, 150, 150), 1)
    for b, s in persons:
        x1, y1, x2, y2 = to_px(b)
        cv2.rectangle(frame, (x1, y1), (x2, y2), PERSON_COLOR, 2)
        label(x1, y1, f"person {s:.2f}", PERSON_COLOR)
    counts = {}
    for b, s, k in objects:
        x1, y1, x2, y2 = to_px(b)
        cv2.rectangle(frame, (x1, y1), (x2, y2), NAME_COLORS[k], 2)
        label(x1, y1, f"{NAMES[k]} {s:.2f}", NAME_COLORS[k])
        counts[NAMES[k]] = counts.get(NAMES[k], 0) + 1
    seen = "  ".join(f"{n}: {c}" for n, c in counts.items())
    status = f"persons: {len(persons)}  {seen}  removed: {len(removed)}   obj conf >= {object_conf:.2f}"
    if fps is not None:
        status += f"   {fps:.1f} FPS"
    cv2.rectangle(frame, (0, 0), (W, 28), (0, 0, 0), -1)
    cv2.putText(frame, status, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return frame


if image_path:
    frame = cv2.imread(image_path)
    if frame is None:
        print("Could not read the image:", image_path)
        sys.exit(1)
    persons, objects, removed = detect(frame)
    draw(frame, persons, objects, removed)
    cv2.imwrite("combined_demo_fast_r7_output.jpg", frame)
    print(f"persons {len(persons)}, objects {len(objects)}, removed {len(removed)}. Saved combined_demo_fast_r7_output.jpg")
    for b, s in persons:
        print(f"  person     score {s:.2f}")
    for b, s, k in objects:
        print(f"  {NAMES[k]:10s} score {s:.2f}")
    for b, s, k in removed:
        print(f"  removed {NAMES[k]:10s} score {s:.2f}")
    if show_window:
        cv2.imshow("Combined demo (press any key to close)", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    sys.exit(0)

if video_path:
    cap = cv2.VideoCapture(video_path)
    source = video_path
elif os.name == "nt":
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    source = f"camera {camera_index}"
else:
    cap = cv2.VideoCapture(camera_index)
    source = f"camera {camera_index}"
if not cap.isOpened():
    print("Could not open", source)
    if not video_path:
        print("Close other apps that use the camera, or try another one: --camera=1")
    sys.exit(1)

print("Source       :", source)
print("Frame size   :", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
print("Keys         : q or Esc = quit | + / - = object threshold | s = save picture")
window = "Combined demo: persons + objects (q = quit)"
fps = None
shots = 0
frame_no = 0
while True:
    ok, frame = cap.read()
    if not ok:
        print("No more frames." if video_path else "The camera stopped sending frames.")
        break
    if mirror:
        frame = cv2.flip(frame, 1)
    t0 = time.perf_counter()
    persons, objects, removed = detect(frame, run_objects=(frame_no % every == 0))
    frame_no += 1
    dt = time.perf_counter() - t0
    fps = 1.0 / dt if fps is None else 0.9 * fps + 0.1 * (1.0 / dt)
    draw(frame, persons, objects, removed, fps)
    if show_window:
        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in (ord("+"), ord("=")):
            object_conf = min(0.95, object_conf + 0.05)
        if key in (ord("-"), ord("_")):
            object_conf = max(0.05, object_conf - 0.05)
        if key == ord("s"):
            shots += 1
            cv2.imwrite(f"combined_demo_fast_r7_shot_{shots}.jpg", frame)
            print(f"Saved combined_demo_fast_r7_shot_{shots}.jpg")
cap.release()
if show_window:
    cv2.destroyAllWindows()

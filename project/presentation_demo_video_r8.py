"""
presentation_demo_video_r8.py  (copy of presentation_demo_video.py with the ROUND 8 objects model
(objects_detector_r8_epoch3.pth, fed the wide 640x352 picture like the person model) - TEST FILE for VIDEO FILES: big frames are made smaller,
and pictures are saved automatically, so no keys are needed. ALSO SPEAKS OBJECTS. READ-ONLY for your project: it only reads two checkpoints.
No old script is changed.)

What it does, in one window:
  - round 7 person model (person_detector_round7_v6_epoch4.pth, 640x352 wide, threshold 0.80)
  - objects model v3 (objects_detector_v3_epoch6.pth: car, bus, truck, motorcycle, bicycle, chair, bench, couch)
  - SPOKEN alert for persons, same rules as alert_demo.py: "Ahead, near.", "Left, far, two people.", "Clear."
    A person box is only spoken once it was seen at the same place in 9 of the last 12 frames,
    so a box that flickers for a moment is ignored (drawn thin and yellow).
  - NEW: the nearest confirmed thing is spoken with its name, person or object:
    "Person, ahead, near."  "Chair, ahead, mid."  "Car, left, far."  "Person, ahead, near, two people."
    Objects need the same 9 of 12 frames as persons. Object names (chair especially) are less sure than "person".

The detection code is a copy of combined_demo_fast_r7.py; the alert code is a copy of alert_demo.py.

Run from : PROJECT_ROOT\\project
Commands :
  ..\\venv\\Scripts\\python.exe .\\presentation_demo_video_r8.py --voice-test   speak one sentence and stop
  ..\\venv\\Scripts\\python.exe .\\presentation_demo_video_r8.py --mirror       laptop webcam facing you
  ..\\venv\\Scripts\\python.exe .\\presentation_demo_video_r8.py                camera facing forward
  ..\\venv\\Scripts\\python.exe .\\presentation_demo_video_r8.py --video=FILE   a video file (backup if the camera fails)

Other options: --mute (no sound), --rate=3, --repeat=6, --person-conf=0.80, --object-conf=0.80,
               --camera=1, --every=3 (objects model on every 3rd frame), --fullscreen

Keys: q or Esc = quit (or Ctrl+C in PowerShell) | s = save picture as presentation_demo_video_r8_shot_N.jpg | o = objects on/off | v = voice on/off
"""
import sys
import time
from collections import Counter, deque

# ------------------------------------------------------------
# settings for the alert (safe to change)
# ------------------------------------------------------------
ZONE_EDGES = [1 / 3, 2 / 3]      # box centre / frame width : left | ahead | right
BAND_EDGES = [0.30, 0.60]        # box height / frame height: far | mid range | near
MARGIN = 0.04                    # a box must cross an edge by this much to change zone or band
HISTORY = 8                      # frames remembered for smoothing the count, zone and nearness
NEEDED = 2                       # frames with a confirmed person, out of HISTORY, before speaking
TRACK_WINDOW = 12                # frames remembered for every box
TRACK_CONFIRM = 9                # a box counts as a person once it was seen in this many of them
TRACK_DROP = 4                   # ... and stops counting when it falls below this many
TRACK_IOU = 0.30                 # overlap needed to call it the same box as in the frame before
GONE_AFTER = 1.5                 # seconds without any person before "Clear"
MIN_GAP = 1.5                    # shortest time between two change alerts
SAY_CLEAR = True                 # say "Clear." when the people are gone

ZONE_WORDS = ["left", "ahead", "right"]
BAND_WORDS = ["far", "mid", "near"]
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five",
                "six", "seven", "eight", "nine", "ten"]


def option(name, default=None):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


REPEAT_EVERY = float(option("repeat", "6"))


# ------------------------------------------------------------
# alert rules (plain Python, no camera and no model needed)
# ------------------------------------------------------------
def classify(value, edges, previous):
    """Which bin `value` falls in (0, 1, 2 ...). If it was in another bin in the
    previous frame it must be past the edge by MARGIN, so a box sitting on an
    edge does not jump back and forth."""
    idx = sum(value >= e for e in edges)
    if previous is None or idx == previous:
        return idx
    if idx > previous and value < edges[idx - 1] + MARGIN:
        return idx - 1
    if idx < previous and value >= edges[idx] - MARGIN:
        return idx + 1
    return idx


def most_common(values):
    """Most frequent value; on a tie the most recent one wins."""
    counts = Counter(values)
    best = max(counts.values())
    for v in reversed(values):
        if counts[v] == best:
            return v


def count_words(count):
    number = NUMBER_WORDS[count] if count < len(NUMBER_WORDS) else str(count)
    return f"{number} people"


def sentence(parts):
    text = ", ".join(parts) + "."
    return text[0].upper() + text[1:]


def phrase(count, zone, band):
    """Full alert: direction first, then nearness, then the count if more than one."""
    parts = [ZONE_WORDS[zone], BAND_WORDS[band]]
    if count > 1:
        parts.append(count_words(count))
    return sentence(parts)


def box_iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


class BoxTracker:
    """Follows every box from frame to frame. A box is 'confirmed' once it has been seen
    in TRACK_CONFIRM of the last TRACK_WINDOW frames, and stays confirmed until it drops
    below TRACK_DROP. update() returns one True/False per detection: confirmed or not."""

    def __init__(self):
        self.tracks = []          # each: {"box": (x1, y1, x2, y2), "hits": deque, "confirmed": bool}

    def update(self, detections):
        pairs = sorted(((box_iou(t["box"], d[:4]), ti, di)
                        for ti, t in enumerate(self.tracks) for di, d in enumerate(detections)),
                       reverse=True)
        track_of = {}
        used_tracks = set()
        for iou, ti, di in pairs:
            if iou < TRACK_IOU:
                break
            if ti in used_tracks or di in track_of:
                continue
            used_tracks.add(ti)
            track_of[di] = ti
        for ti, t in enumerate(self.tracks):
            if ti not in used_tracks:
                t["hits"].append(0)
        for di, d in enumerate(detections):
            if di in track_of:
                t = self.tracks[track_of[di]]
                t["box"] = d[:4]
                t["hits"].append(1)
            else:
                self.tracks.append({"box": d[:4], "hits": deque([1], maxlen=TRACK_WINDOW), "confirmed": False})
                track_of[di] = len(self.tracks) - 1
        for t in self.tracks:
            seen = sum(t["hits"])
            if seen >= TRACK_CONFIRM:
                t["confirmed"] = True
            elif seen < TRACK_DROP:
                t["confirmed"] = False
        flags = [self.tracks[track_of[di]]["confirmed"] for di in range(len(detections))]
        self.tracks = [t for t in self.tracks if sum(t["hits"]) > 0]
        return flags

    def reset(self):
        self.tracks = []


class Announcer:
    """Give it the detections of every frame; it returns the sentence to speak
    now, or None. It keeps no pictures, only the last few frame summaries."""

    def __init__(self, repeat_every=6.0):
        self.repeat_every = repeat_every
        self.history = deque(maxlen=HISTORY)   # (count, zone, band) or None per frame
        self.prev_zone = None
        self.prev_band = None
        self.present = False
        self.last_seen = None                  # time of the last frame with a person
        self.last_said = None                  # (count, zone, band) of the last alert
        self.last_time = None                  # when it was said
        self.state = None                      # current steady (count, zone, band), for the screen
        self.tracker = BoxTracker()
        self.flags = []                        # one True/False per detection of the last frame

    def update(self, detections, frame_w, frame_h, now):
        self.flags = self.tracker.update(detections)
        detections = [d for d, ok in zip(detections, self.flags) if ok]    # confirmed boxes only
        if detections:
            # nearest = tallest box
            x1, y1, x2, y2, _ = max(detections, key=lambda d: d[3] - d[1])
            zone = classify(((x1 + x2) / 2) / frame_w, ZONE_EDGES, self.prev_zone)
            band = classify((y2 - y1) / frame_h, BAND_EDGES, self.prev_band)
            self.prev_zone, self.prev_band = zone, band
            self.history.append((len(detections), zone, band))
            self.last_seen = now
        else:
            self.history.append(None)

        seen = [h for h in self.history if h is not None]

        if not self.present and len(seen) >= NEEDED:
            self.present = True
        if self.present and (self.last_seen is None or now - self.last_seen > GONE_AFTER):
            self.present = False
            self.state = None
            self.prev_zone = self.prev_band = None
            self.history.clear()
            self.tracker.reset()
            if self.last_said is not None:
                self.last_said = None
                self.last_time = now
                return "Clear." if SAY_CLEAR else None
            return None

        if not self.present or not seen:
            return None

        count = most_common([h[0] for h in seen])
        zone = most_common([h[1] for h in seen])
        band = most_common([h[2] for h in seen])
        self.state = (count, zone, band)

        changed_parts = []
        if self.last_said is None:
            speak = True                                   # a person has appeared
        else:
            old_count, old_zone, old_band = self.last_said
            since = now - self.last_time
            became_near = band == 2 and old_band != 2
            changed = zone != old_zone or band > old_band or count > old_count
            speak = (became_near
                     or (changed and since >= MIN_GAP)
                     or since >= self.repeat_every)
            if changed and since < self.repeat_every:
                # say only what changed, so the sentence is over quickly
                if zone != old_zone:
                    changed_parts.append(ZONE_WORDS[zone])
                if band > old_band:
                    changed_parts.append(BAND_WORDS[band])
                if count > old_count:
                    changed_parts.append(count_words(count))
        if not speak:
            return None
        self.last_said = self.state
        self.last_time = now
        return sentence(changed_parts) if changed_parts else phrase(count, zone, band)


# ------------------------------------------------------------
# speech (Windows built-in voices, offline)
# ------------------------------------------------------------
class Speaker:
    """Speaks without stopping the video. A new sentence cuts off the old one."""

    def __init__(self, mute=False):
        self.voice = None
        if mute:
            print("Speech     : muted (text only)")
            return
        try:
            import win32com.client
            self.voice = win32com.client.Dispatch("SAPI.SpVoice")
            chosen = None
            voices = self.voice.GetVoices()
            for i in range(voices.Count):
                v = voices.Item(i)
                if "United States" in v.GetDescription():
                    self.voice.Voice = v
                    chosen = v.GetDescription()
                    break
            self.voice.Rate = max(-10, min(10, int(option("rate", "3"))))
            if chosen:
                print("Speech     :", chosen, "| rate", self.voice.Rate)
            else:
                print("Speech     : no English (United States) voice found, using the Windows default")
        except Exception as e:
            self.voice = None
            print("Speech     : NOT AVAILABLE, text only. Reason:", e)
            print("             Install it with: ..\\venv\\Scripts\\python.exe -m pip install pywin32")

    def say(self, text):
        print("SAY:", text)
        if self.voice is not None:
            try:
                self.voice.Speak(text, 3)      # 1 = do not wait, 2 = stop the sentence before
            except Exception as e:
                print("Speech failed:", e)

    def wait(self, seconds=10):
        if self.voice is not None:
            self.voice.WaitUntilDone(int(seconds * 1000))



# ------------------------------------------------------------
# NEW in presentation_demo_objects.py: alert for persons AND objects
# ------------------------------------------------------------
class ThingAnnouncer:
    """Like Announcer, but it speaks the NEAREST confirmed thing, person or object, with its name:
         "Person, ahead, near."   "Chair, ahead, mid."   "Car, left, far."
       When more than one person is confirmed, the count is added: "Person, ahead, near, two people."
       Nearest = tallest box compared with the frame height; a thing in the 'ahead' zone wins a tie.
       Every name has its own BoxTracker, so a box is only spoken once it was seen in 9 of the last 12 frames."""

    def __init__(self, repeat_every=6.0):
        self.repeat_every = repeat_every
        self.history = deque(maxlen=HISTORY)   # (people, kind, zone, band) or None per frame
        self.prev = None                       # (kind, zone, band) of the previous frame, for the edge margin
        self.present = False
        self.last_seen = None
        self.last_said = None
        self.last_time = None
        self.state = None
        self.person_tracker = BoxTracker()
        self.object_trackers = {}              # name -> BoxTracker
        self.flags = []                        # per person detection: confirmed or not
        self.object_flags = []                 # per object detection: confirmed or not

    def describe(self):
        return self.phrase(*self.state) if self.state else "nothing"

    @staticmethod
    def phrase(people, kind, zone, band):
        parts = [kind, ZONE_WORDS[zone], BAND_WORDS[band]]
        if people > 1 or (people == 1 and kind != "person"):
            parts.append(ThingAnnouncer.people_words(people))
        return sentence(parts)

    @staticmethod
    def people_words(people):
        return "one person" if people == 1 else count_words(people)

    def update(self, person_dets, object_dets, frame_w, frame_h, now):
        self.flags = self.person_tracker.update(person_dets)
        things = [("person", d) for d, ok in zip(person_dets, self.flags) if ok]
        people = len(things)
        self.object_flags = [False] * len(object_dets)
        for name in set(d[5] for d in object_dets):
            idx = [i for i, d in enumerate(object_dets) if d[5] == name]
            tracker = self.object_trackers.setdefault(name, BoxTracker())
            for i, ok in zip(idx, tracker.update([object_dets[i][:5] for i in idx])):
                self.object_flags[i] = ok
                if ok:
                    things.append((name, object_dets[i]))
        for name, tracker in self.object_trackers.items():     # names not seen this frame
            if name not in set(d[5] for d in object_dets):
                tracker.update([])

        if things:
            def rank(t):
                d = t[1]
                centre = ((d[0] + d[2]) / 2) / frame_w
                return ((d[3] - d[1]) / frame_h, 1 if 1 / 3 <= centre < 2 / 3 else 0)
            kind, d = max(things, key=rank)
            same = self.prev is not None and self.prev[0] == kind
            zone = classify(((d[0] + d[2]) / 2) / frame_w, ZONE_EDGES, self.prev[1] if same else None)
            band = classify((d[3] - d[1]) / frame_h, BAND_EDGES, self.prev[2] if same else None)
            self.prev = (kind, zone, band)
            self.history.append((people, kind, zone, band))
            self.last_seen = now
        else:
            self.history.append(None)

        seen = [h for h in self.history if h is not None]
        if not self.present and len(seen) >= NEEDED:
            self.present = True
        if self.present and (self.last_seen is None or now - self.last_seen > GONE_AFTER):
            self.present = False
            self.state = None
            self.prev = None
            self.history.clear()
            if self.last_said is not None:
                self.last_said = None
                self.last_time = now
                return "Clear." if SAY_CLEAR else None
            return None
        if not self.present or not seen:
            return None

        people = most_common([h[0] for h in seen])
        kind = most_common([h[1] for h in seen])
        zone = most_common([h[2] for h in seen])
        band = most_common([h[3] for h in seen])
        self.state = (people, kind, zone, band)

        parts = []
        if self.last_said is None:
            speak = True
        else:
            o_people, o_kind, o_zone, o_band = self.last_said
            since = now - self.last_time
            became_near = band == 2 and (o_band != 2 or kind != o_kind)
            changed = kind != o_kind or zone != o_zone or band > o_band or people > o_people
            speak = became_near or (changed and since >= MIN_GAP) or since >= self.repeat_every
            if changed and kind == o_kind and since < self.repeat_every:
                if zone != o_zone:
                    parts.append(ZONE_WORDS[zone])
                if band > o_band:
                    parts.append(BAND_WORDS[band])
                if people > o_people:
                    parts.append(self.people_words(people))
        if not speak:
            return None
        self.last_said = self.state
        self.last_time = now
        return sentence(parts) if parts else self.phrase(people, kind, zone, band)


if "--voice-test" in sys.argv:
    speaker = Speaker()
    speaker.say("Voice test. Ahead, near, two people.")
    speaker.wait()
    sys.exit(0)

# ------------------------------------------------------------
# from here on: copy of the detection code in combined_demo_fast_r7.py
# ------------------------------------------------------------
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
OBJECT_MODEL = "objects_detector_r8_epoch3.pth"     # round 8: fed 640x352 like the person model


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
        of = object_model(xw)[0] if run_objects else None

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
        out = of[0:15].reshape(3, 5, gh, gw)
        cx = (wx + out[:, 0]) * CELL
        cy = (wy + out[:, 1]) * CELL
        w = out[:, 2] * SIZE_UNIT
        h = out[:, 3] * SIZE_UNIT
        boxes = torch.stack([((cx - w / 2).clamp(off_x, off_x + new_w) - off_x) * to320x,
                             ((cy - h / 2).clamp(off_y, off_y + new_h) - off_y) * to320y,
                             ((cx + w / 2).clamp(off_x, off_x + new_w) - off_x) * to320x,
                             ((cy + h / 2).clamp(off_y, off_y + new_h) - off_y) * to320y], dim=-1).reshape(-1, 4)
        something = torch.sigmoid(out[:, 4]).reshape(-1)
        names = torch.softmax(of[15:15 + 3 * len(NAMES)].reshape(3, len(NAMES), gh, gw), dim=1)
        names = names.permute(0, 2, 3, 1).reshape(-1, len(NAMES))
        _last_objects = [(b, s, k) for k in range(len(NAMES)) for b, s in pick(boxes, something * names[:, k], object_conf)]
    objects, removed = [], []
    for b, s, k in _last_objects:
        share = max((inside_share(b, p) for p, _ in persons), default=0.0)
        (removed if cover > 0 and share >= cover else objects).append((b, s, k))
    return persons, objects, removed


# ------------------------------------------------------------
# new for the presentation: drawing and main loop
# ------------------------------------------------------------
fullscreen = "--fullscreen" in sys.argv
autosave = float(option("autosave", "2"))       # seconds between automatic pictures (0 = off)
MAX_WIDTH = 1280                                # bigger frames are made this wide first


def to_pixels(b, W, H):
    sx, sy = W / IMAGE_SIZE, H / IMAGE_SIZE
    return int(b[0] * sx), int(b[1] * sy), int(b[2] * sx), int(b[3] * sy)


def draw_screen(frame, person_dets, flags, objects, fps, state, last_text, show_objects, voice_on):
    H, W = frame.shape[:2]

    def label(x1, y1, text, color):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = y1 - 6 if y1 - th - 10 > 28 else max(y1, 28) + th + 8
        cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 6, ty + 4), color, -1)
        cv2.putText(frame, text, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    for edge in ZONE_EDGES:                                            # left | ahead | right lines
        cv2.line(frame, (int(W * edge), 28), (int(W * edge), H - 28), (160, 160, 160), 1)
    counts = {}
    if show_objects:
        for b, s, k in objects:
            x1, y1, x2, y2 = to_pixels(b, W, H)
            cv2.rectangle(frame, (x1, y1), (x2, y2), NAME_COLORS[k], 2)
            label(x1, y1, f"{NAMES[k]} {s:.2f}", NAME_COLORS[k])
            counts[NAMES[k]] = counts.get(NAMES[k], 0) + 1
    for (x1, y1, x2, y2, s), counted in zip(person_dets, flags):
        color = PERSON_COLOR if counted else (0, 220, 255)            # green = counted, yellow = not yet
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if counted else 1)
        label(x1, y1, f"person {s:.2f}" if counted else f"checking {s:.2f}", color)

    status = f"persons: {sum(flags)}"
    if counts:
        status += "   " + "  ".join(f"{n}: {c}" for n, c in counts.items())
    status += f"   {fps:.1f} FPS" if fps else ""
    status += "" if voice_on else "   VOICE OFF"
    cv2.rectangle(frame, (0, 0), (W, 28), (0, 0, 0), -1)
    cv2.putText(frame, status, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    bottom = "now: " + state
    if last_text:
        bottom += "   |   said: " + last_text
    cv2.rectangle(frame, (0, H - 28), (W, H), (0, 0, 0), -1)
    cv2.putText(frame, bottom, (8, H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    return frame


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

speaker = Speaker(mute="--mute" in sys.argv)
announcer = ThingAnnouncer(REPEAT_EVERY)
print("Source       :", source)
print("Keys         : q or Esc = quit | s = save picture | o = objects on/off | v = voice on/off")

window = "ROUND 8 objects test: persons + objects (q = quit)"
if show_window:
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    if fullscreen:
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
fps = None
shots = 0
frame_no = 0
last_text = ""
last_save = time.monotonic()
show_objects = True
voice_on = True
try:
  while True:
    ok, frame = cap.read()
    if not ok:
        print("No more frames." if video_path else "The camera stopped sending frames.")
        break
    if mirror:
        frame = cv2.flip(frame, 1)
    if frame.shape[1] > MAX_WIDTH:
        frame = cv2.resize(frame, (MAX_WIDTH, int(round(frame.shape[0] * MAX_WIDTH / frame.shape[1]))),
                           interpolation=cv2.INTER_AREA)
    H, W = frame.shape[:2]
    if frame_no == 0:
        print("Frame size   :", W, "x", H, "(after making it smaller)" if W == MAX_WIDTH else "")
    t0 = time.perf_counter()
    persons, objects, removed = detect(frame, run_objects=show_objects and (frame_no % every == 0))
    frame_no += 1
    dt = time.perf_counter() - t0
    fps = 1.0 / dt if fps is None else 0.9 * fps + 0.1 * (1.0 / dt)

    person_dets = [(*to_pixels(b, W, H), s) for b, s in persons]
    object_dets = [(*to_pixels(b, W, H), s, NAMES[k]) for b, s, k in objects] if show_objects else []
    text = announcer.update(person_dets, object_dets, W, H, time.monotonic())
    if text:
        last_text = text
        if voice_on:
            speaker.say(text)
        else:
            print("(voice off) would say:", text)

    if autosave > 0 and time.monotonic() - last_save >= autosave:
        save_now = True
        last_save = time.monotonic()
    else:
        save_now = False
    if show_window or save_now:
        flags = announcer.flags if len(announcer.flags) == len(person_dets) else [True] * len(person_dets)
        draw_screen(frame, person_dets, flags, objects if show_objects else [], fps,
                    announcer.describe(), last_text, show_objects, voice_on)
        if save_now:
            shots += 1
            while os.path.exists(f"presentation_demo_video_r8_shot_{shots}.jpg"):
                shots += 1
            cv2.imwrite(f"presentation_demo_video_r8_shot_{shots}.jpg", frame)
            print(f"Auto-saved presentation_demo_video_r8_shot_{shots}.jpg")
    if show_window:
        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            shots += 1
            while os.path.exists(f"presentation_demo_video_r8_shot_{shots}.jpg"):   # never overwrite an old picture
                shots += 1
            cv2.imwrite(f"presentation_demo_video_r8_shot_{shots}.jpg", frame)
            print(f"Saved presentation_demo_video_r8_shot_{shots}.jpg")
        if key == ord("o"):
            show_objects = not show_objects
            print("Objects:", "on" if show_objects else "off")
        if key == ord("v"):
            voice_on = not voice_on
            print("Voice:", "on" if voice_on else "off")
except KeyboardInterrupt:
    print("Stopped with Ctrl+C.")
cap.release()
if show_window:
    cv2.destroyAllWindows()

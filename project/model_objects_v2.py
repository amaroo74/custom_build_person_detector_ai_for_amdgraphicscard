"""
model_objects_v2.py - the BIGGER objects model (about 5.8M parameters, 4 times model_objects_v1).

A separate model. It does not replace or change any other model; model_v4.py is only read
for its building blocks (ConvBlock, ResBlock, upsample2x).

Same design as the person model, but wider and with more layers:
    stem 24 -> 48 -> 96 -> 192 -> 256 channels (fine path, 20x20), coarse path 320 channels (10x10)
Same OUTPUT as model_objects_v1.py, so the same label encoder, loss, scoring and demo code work:
    [B, 39, 20, 20]
    channels 0..14 : 3 slots x (x, y, w, h, objectness logit); objectness = "a listed thing is here"
    channels 15..38: for each of the 3 slots, 8 name scores (logits) in the order of NAMES
    score of a box for one name = sigmoid(objectness) * softmax(name scores)[name]

It is trained from zero (no other checkpoint fits its layer sizes, and no pretrained network is used).

DirectML rules: no in-place slice assignment, output built with torch.cat, no tensor
with more than 5 dimensions.
"""
import torch
import torch.nn as nn

from model_v4 import OBJECTNESS_PRIOR_LOGIT, ConvBlock, ResBlock, upsample2x

NAMES = ["car", "bus", "truck", "motorcycle", "bicycle", "chair", "bench", "couch"]
OFFSET_RADIUS = 2.5          # same x, y range as model_v5.py


class ObjectDetectorV2(nn.Module):

    def __init__(self, num_boxes=3):
        super().__init__()
        self.num_boxes = num_boxes

        self.stem = ConvBlock(3, 24, stride=2)                                           # 320 -> 160
        self.stage_a = nn.Sequential(ConvBlock(24, 48), nn.MaxPool2d(2))                 # -> 80
        self.stage_b = nn.Sequential(ConvBlock(48, 96), ResBlock(96), nn.MaxPool2d(2))   # -> 40
        self.stage_c = nn.Sequential(ConvBlock(96, 192), ResBlock(192), ResBlock(192), nn.MaxPool2d(2))   # -> 20
        self.stage_d = nn.Sequential(ConvBlock(192, 256), ResBlock(256), ResBlock(256))  # fine path, 20x20
        self.coarse = nn.Sequential(nn.MaxPool2d(2), ConvBlock(256, 320), ResBlock(320), ResBlock(320))   # 10x10
        self.fuse = nn.Sequential(ConvBlock(576, 256, kernel_size=1), ResBlock(256))     # 256 + 320 -> 256

        self.detection_head = nn.Conv2d(256, num_boxes * 5, kernel_size=1)
        self.name_head = nn.Conv2d(256, num_boxes * len(NAMES), kernel_size=1)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.detection_head.weight, std=0.01)
        nn.init.normal_(self.name_head.weight, std=0.01)
        with torch.no_grad():
            for i in range(num_boxes):
                self.detection_head.bias[i * 5 + 4] = OBJECTNESS_PRIOR_LOGIT

    def forward(self, x):

        x = (x - 0.5) / 0.25

        x = self.stem(x)
        x = self.stage_a(x)
        x = self.stage_b(x)
        x = self.stage_c(x)

        fine = self.stage_d(x)

        coarse = self.coarse(fine)
        coarse = upsample2x(coarse)

        x = torch.cat([fine, coarse], dim=1)
        x = self.fuse(x)

        raw = self.detection_head(x)
        names = self.name_head(x)

        span = 1.0 + 2.0 * OFFSET_RADIUS

        parts = []
        for i in range(self.num_boxes):
            s = i * 5
            parts.append(torch.sigmoid(raw[:, s:s + 2]) * span - OFFSET_RADIUS)  # x, y
            parts.append(torch.sigmoid(raw[:, s + 2:s + 4]))                      # w, h
            parts.append(raw[:, s + 4:s + 5])                                     # objectness logit
        parts.append(names)                                                       # 24 name logits

        return torch.cat(parts, dim=1)


if __name__ == "__main__":

    import time

    torch.manual_seed(0)
    m = ObjectDetectorV2().eval()
    x = torch.rand(2, 3, 320, 320)
    with torch.no_grad():
        out = m(x)
        t0 = time.time()
        for _ in range(5):
            m(x[:1])
        dt = (time.time() - t0) / 5
    print("Output shape :", tuple(out.shape), "(expected (2, 39, 20, 20))")
    print("Parameters   :", sum(q.numel() for q in m.parameters()))
    print("Start chance of 'a thing is here':", round(float(torch.sigmoid(out[0, 4, 0, 0])), 3), "(expected about 0.01)")
    print(f"One picture on the CPU: {dt * 1000:.0f} ms  ({1 / dt:.1f} per second)")

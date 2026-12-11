"""
model_v6.py - V5 network + a "kind" output (person / animal / object)

The first 15 output channels are EXACTLY the V5 output (same layers, same parameter
names, same decoding), so a V5 checkpoint loads into this model and gives the same boxes:
    3 slots x (x, y, w, h, objectness logit)
"objectness" now means "a person, an animal or a listed object is here".

9 new channels follow: for each of the 3 slots, 3 kind scores (logits) in the order
    0 = person, 1 = animal, 2 = object
Full output: [B, 24, 20, 20].
    person score of a slot = sigmoid(objectness) * softmax(kind scores)[person]

The new layer (kind_head) is not in a V5 checkpoint. It starts with zero weights and a
bias of (+4, 0, 0), so before any training every box is called "person" with 96%:
a freshly loaded V5 checkpoint behaves almost exactly like the V5 model.

Same DirectML rules as V4/V5: no in-place slice assignment, output built with torch.cat,
no tensor with more than 5 dimensions.
"""
import torch
import torch.nn as nn

from model_v4 import upsample2x
from model_v5 import OFFSET_RADIUS, PersonDetectorV5

KINDS = ["person", "animal", "object"]
KIND_START_BIAS = 4.0


class PersonDetectorV6(PersonDetectorV5):

    def __init__(self, num_boxes=3):
        super().__init__(num_boxes=num_boxes)
        self.kind_head = nn.Conv2d(160, num_boxes * len(KINDS), kernel_size=1)
        with torch.no_grad():
            self.kind_head.weight.zero_()
            self.kind_head.bias.zero_()
            for i in range(num_boxes):
                self.kind_head.bias[i * len(KINDS)] = KIND_START_BIAS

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
        kinds = self.kind_head(x)

        span = 1.0 + 2.0 * OFFSET_RADIUS

        parts = []
        for i in range(self.num_boxes):
            s = i * 5
            parts.append(torch.sigmoid(raw[:, s:s + 2]) * span - OFFSET_RADIUS)  # x, y
            parts.append(torch.sigmoid(raw[:, s + 2:s + 4]))                      # w, h
            parts.append(raw[:, s + 4:s + 5])                                     # objectness logit
        parts.append(kinds)                                                       # 9 kind logits

        return torch.cat(parts, dim=1)


if __name__ == "__main__":

    torch.manual_seed(0)
    v5 = PersonDetectorV5().eval()
    v6 = PersonDetectorV6().eval()
    missing, unexpected = v6.load_state_dict(v5.state_dict(), strict=False)
    x = torch.rand(2, 3, 320, 320)
    with torch.no_grad():
        a, b = v5(x), v6(x)
    print("Output shape        :", tuple(b.shape), "(expected (2, 24, 20, 20))")
    print("Not in a V5 file    :", sorted(missing), "| unexpected:", sorted(unexpected))
    print("First 15 channels equal V5:", bool(torch.allclose(a, b[:, :15], atol=1e-6)))
    p = torch.softmax(b[:, 15:18], dim=1)
    print("Kind at start (person, animal, object):", [round(float(v), 3) for v in p[0, :, 0, 0]])
    print("Parameters:", sum(q.numel() for q in v6.parameters()))

"""
r7_final_test.py - ROUND 7, pipeline step 14: scores the final test boxes (dets_test_round7_e4.json,
3,000 COCO test pictures, round 7 person model at 640x352) ONCE, with the validation rules of
r7_score_val.py (evalcore.py, merge 0.60). It refuses to run when PIPELINE.md already has a
"Step 14 final test:" line. The number is reported as it is; nothing is tuned on it.
Run from : project folder
Command  : python3 ml_pipeline/r7_final_test.py
Writes   : ml_pipeline\\r7_final_test.json and the "Step 14 final test:" line in PIPELINE.md
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import evalcore as E

pipeline = open("ml_pipeline/PIPELINE.md").read()
if "Step 14 final test:" in pipeline:
    print("STOP: the final test was already scored (see PIPELINE.md). It is scored only once.")
    sys.exit(1)
truth = E.load_truth(("test",))
images = E.load_dets("ml_pipeline/dets_test_round7_e4.json", truth)
free = [im for im in images if im["free"]]
person = [im for im in images if len(im["gts"])]
rows = []
for c in [0.70, 0.80]:
    a, b = E.evaluate(free, c, 0.60), E.evaluate(person, c, 0.60)
    rows.append(dict(conf=c, fp100=round(100 * a["fp"] / len(free), 2), prec=round(b["precision"], 4), rec=round(b["recall"], 4),
                     rec_ml=round(E.recall_between(b["found"], 96, 1e9)[0], 4), rec_l=round(E.recall_between(b["found"], 192, 1e9)[0], 4)))
out = {"n_images": len(images), "n_free": len(free), "n_person_images": len(person), "rows": rows}
json.dump(out, open("ml_pipeline/r7_final_test.json", "w"), indent=1)
print(json.dumps(out, indent=1))
r8 = next(r for r in rows if r["conf"] == 0.80); r7 = next(r for r in rows if r["conf"] == 0.70)
line = (f"- Step 14 final test: 2026-10-16, round 7 epoch 4 at 640x352 on the 3,000 COCO test pictures ({len(free)} person-free, {len(person)} with persons), scored once by r7_final_test.py: "
        f"at 0.80 {r8['fp100']} false person boxes per 100 person-free pictures, {100 * r8['rec_ml']:.1f}% of medium and large persons found, "
        f"{100 * r8['rec']:.1f}% of all persons, large persons {100 * r8['rec_l']:.1f}%, precision {100 * r8['prec']:.1f}%; "
        f"at 0.70 {r7['fp100']} / {100 * r7['rec_ml']:.1f}% / {100 * r7['rec']:.1f}%. Validation for comparison at 0.80: 4.03 / 71.2% / 35.5%.\n")
with open("ml_pipeline/PIPELINE.md", "a") as f:
    f.write(line)
print(line)

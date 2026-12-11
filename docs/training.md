# Training inputs

Run from the project directory after restoring the original inputs and checkpoint files. The original trainers use DirectML device 0. Run --check-data before a full job.

| Job | Shared input | Additional inputs under ml_pipeline | Warm start | Resume |
|---|---|---|---|---|
| Round 7 person | splits.csv | r3_records.jsonl, r6_oi_bag_records_verified.jsonl | person_detector_round6_v6_epoch4.pth | person_detector_round7_resume.pth |
| Round 8 objects | splits.csv | r4_records.jsonl, r5_oi_records.jsonl | objects_detector_v3_epoch6.pth | objects_detector_r8_resume.pth |

Use dataset/train2017, dataset/val2017, and dataset/openimages/images for the image roots. Preserve the original manifests and frozen test inputs with the private training artifacts. The evaluation scripts require the corresponding input records, local images, or saved detection dumps.

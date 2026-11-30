# Accuracy: Timed test: everyday photos

Saved outlines against the COCO val2017 ground truth; found = IoU >= 0.5; objects the rule asks for: 32 x 32 px or more; warm-up images left out.

| | manual | ai |
|---|---|---|
| Objects the rule asks for | 35 | 24 |
| Found (IoU >= 0.5) | 11 (31%) | 13 (54%) |
| IoU of found objects, median | 0.90 | 0.92 |
| IoU of found objects, mean | 0.87 | 0.87 |
| Found ones from AI suggestions | 0 | 8 |
| Smaller objects outlined too | 2 | 5 |
| Extra outlines (no ground-truth partner) | 3 | 15 |

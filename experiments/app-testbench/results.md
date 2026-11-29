# App test bench: results

What each set does and the predictions: README.md. Per object / photo / file: `results/*.json`.

## A. Click and box

| Objects | n | IoU 1 click | 3 clicks | 5 clicks | Median clicks to 85% | Reach 85% in 20 | Box IoU | Sloppy box IoU |
|---|---|---|---|---|---|---|---|---|
| All | 102 | 0.61 | 0.79 | 0.85 | 3.0 | 87/102 (85%) | 0.79 | 0.75 |
| Small | 34 | 0.56 | 0.71 | 0.79 | 10.0 | 25/34 (74%) | 0.73 | 0.72 |
| Medium | 34 | 0.68 | 0.80 | 0.84 | 3.0 | 29/34 (85%) | 0.79 | 0.77 |
| Large | 34 | 0.58 | 0.86 | 0.91 | 2.0 | 33/34 (97%) | 0.86 | 0.76 |
| Thin | 15 | 0.51 | 0.73 | 0.79 | 7 | 9/15 (60%) | 0.72 | 0.71 |
| In pieces | 10 | 0.56 | 0.68 | 0.76 | 14.5 | 5/10 (50%) | 0.67 | 0.66 |
| Low contrast (under 19.9) | 25 | 0.47 | 0.72 | 0.81 | 4 | 19/25 (76%) | 0.74 | 0.73 |
| None of these three | 62 | 0.67 | 0.83 | 0.87 | 2.0 | 58/62 (94%) | 0.82 | 0.76 |

Seconds per click (this laptop, CPU, the photo open for 2 s first): first click median 0.09 (90% under 1.72); later clicks median 0.06 (90% under 0.07).

## B. Find my labels

| True objects | Found |
|---|---|
| All | 43/76 (57%) |
| Medium and large | 38/55 (69%) |
| Small | 5/21 (24%) |
| dog | 4/4 (100%) |
| car | 18/26 (69%) |
| bicycle | 5/13 (38%) |
| chair | 11/24 (46%) |
| bottle | 5/9 (56%) |

Finds right: 43/72 (60%). Seconds per press: first 7.0 (loads the model), then median 0.75, slowest 1.23.

## C. Label suggestion

|  |  |
|---|---|
| Objects saved | 55 |
| Suggestion shown, and right | 46/54 (85%) |
| Pre-selected, and right | 5/6 (83%) |
| Pre-selected at all | 6/55 (11%) |
| "Maybe a new label?" on a label's first object | 4/4 (100%) |
| "Maybe a new label?" on later objects (false note) | 33/50 (66%) |

## D. Learning loop, end to end

| Done photos | Objects learned from | Proposals right (10 unseen photos) | Objects found | Training minutes (incl. setup) | mAP50 on its own held-out photos | Seconds per photo for proposals |
|---|---|---|---|---|---|---|
| 8 | 13 | 11/14 (79%) | 11/17 (65%) | 2.1 | 1.00 | 0.09 |
| 16 | 25 | 11/14 (79%) | 11/17 (65%) | 3.6 | 1.00 | 0.07 |
| 32 | 43 | 12/16 (75%) | 12/17 (71%) | 6.8 | 1.00 | 0.07 |

## D2. Learning loop, labels COCO doesn't know (feline, canine)

| Done photos | Objects learned from | Proposals right (10 unseen photos) | Objects found | Training minutes (incl. setup) | mAP50 on its own held-out photos | Seconds per photo for proposals |
|---|---|---|---|---|---|---|
| 8 | 13 | 0/1 (0%) | 0/17 (0%) | 2.1 | 1.00 | 0.06 |
| 16 | 25 | 3/18 (17%) | 3/17 (18%) | 3.7 | 0.84 | 0.07 |
| 32 | 43 | 3/15 (20%) | 3/17 (18%) | 6.7 | 0.55 | 0.07 |

## E. Export round trip

| Export | Images | Objects | IoU with what went in, lowest / median |
|---|---|---|---|
| COCO | 32 (split {'train': 23, 'valid': 6, 'test': 3}) | 43 of 43 | 0.992 / 1.000 |
| yolo-seg | 32 | 43 lines of 43 objects | 0.992 / 1.000 |
| yolo-det | 32 | 43 lines of 43 objects | 0.945 / 0.986 |

Ultralytics' own dataset check on the unzipped YOLO export, started from another folder: accepted: 2 labels, train folder inside the export.

## F. Odd files

| File | Stored as | Box IoU | Box s | Export IoU | Browser shows | Browser vs AI pixels (mean difference, 0–255) | Verdict |
|---|---|---|---|---|---|---|---|
| plain.jpg | 640×429 | 0.938 | 4.77 | 0.938 | 640×429 | 8.4 | works |
| phone_rotated_3.jpg | 640×429 | 0.939 | 1.69 | 0.939 | 640×429 | 5.3 | works |
| phone_rotated_6.jpg | 640×429 | 0.938 | 1.8 | 0.938 | 640×429 | 5.3 | works |
| phone_rotated_8.jpg | 640×429 | 0.939 | 1.71 | 0.939 | 640×429 | 5.2 | works |
| greyscale.png | 640×429 | 0.937 | 1.72 | 0.937 | 640×429 | 5.3 | works |
| transparent_border.png | 640×429 | 0.938 | 1.72 | 0.938 | 640×429 | 8.1 | works |
| 16bit.png | 640×429 | 0.937 | 1.81 | 0.937 | 640×429 | 5.2 | works |
| 16bit.tif | 640×429 | 0.937 | 1.73 | 0.937 | 640×429 | 5.2 | works |
| cmyk.jpg | 640×429 | 0.938 | 1.71 | 0.938 | 640×429 | 5.3 | works |
| palette.png | 640×429 | 0.935 | 1.72 | 0.935 | 640×429 | 8.1 | works |
| photo.bmp | 640×429 | 0.938 | 1.71 | 0.938 | 640×429 | 5.3 | works |
| photo_8bit.tif | 640×429 | 0.938 | 1.76 | 0.938 | 640×429 | 8.1 | works |
| huge_8000.jpg | 8000×5362 | 0.929 | 0.64 | 0.929 | 8000×5362 | 5.5 | works |
| tiny_64.png | 64×43 | 0.779 | 0.09 | 0.779 | 64×43 | 5.2 | works |
| panorama_4000x300.jpg | 4000×300 | 0.93 | 0.09 | 0.93 | 4000×300 | 5.1 | works |
| PHOTO_CAPITALS.JPG | 640×429 | 0.938 | 1.7 | 0.938 | 640×429 | 8.4 | works |
| café ü 写真.jpg | 640×429 | 0.938 | 1.73 | 0.938 | 640×429 | 8.4 | works |
| same_name.jpg | 640×429 | 0.938 | 1.8 | 0.938 | 640×429 | 8.1 | works |
| same_name.jpg | 640×429 | 0.935 | 1.77 | 0.935 | 640×429 | 5.4 | works |
| damaged.jpg | skipped (named) | – | – | – | – | – | as expected |
| photo.webp | skipped (named) | – | – | – | – | – | as expected |
| empty.jpg | skipped (named) | – | – | – | – | – | as expected |
| notes.png | skipped (named) | – | – | – | – | – | as expected |

## Follow-up: which first-click mask for whole objects (set A, offline)

Each cell: IoU after 1 click / after 5 clicks / median clicks to 85%.

| Objects | n | score | largest | near | best of 3 |
|---|---|---|---|---|---|
| All | 102 | 0.61 / 0.85 / 3 | 0.51 / 0.84 / 4 | 0.62 / 0.84 / 3 | 0.75 / 0.85 / 3 |
| Small | 34 | 0.56 / 0.79 / 10 | 0.28 / 0.78 / 8.5 | 0.57 / 0.79 / 10 | 0.68 / 0.79 / 9 |
| Medium | 34 | 0.68 / 0.84 / 3 | 0.48 / 0.84 / 3.5 | 0.69 / 0.85 / 3 | 0.77 / 0.85 / 2.5 |
| Large | 34 | 0.58 / 0.91 / 2 | 0.78 / 0.90 / 1 | 0.60 / 0.90 / 2 | 0.79 / 0.90 / 1 |


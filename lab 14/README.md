# Lab 14 | Reading detector errors

[Open in Google Colab](https://colab.research.google.com/github/AtifAliShah/ComputerVision-LABS/blob/main/lab%2014/Lab14_Ulcer_Detection.ipynb) / [Pedestrian overlap demo](explore.html)

## How many detections survive?

Download the HTML demo and open it in a browser. Move the two illustrated pedestrians closer together. Watch when suppression removes the lower-scoring box even though both people remain visible.

## Synthetic ulcer localization

Run all notebook cells on CPU. A linear SVM scans two window sizes using HOG and LBP features. Seed 27 generates 50 training frames and 24 test frames.

![Box overlay, stacked detection counts and F1 curve](benchmark.svg)

| View | What to look for |
|---|---|
| Overlay | Cyan marks reference boxes. Orange shows detections at margin zero. |
| Counts | Raising the cutoff can remove false alarms and correct detections together. |
| F1 | The peak shows where precision and recall balance on this test sample. Select deployment thresholds on separate validation data. |

**AP at IoU 0.50 was 0.988** on 48 synthetic targets. Repeated layouts simplify the task. No clinical images, pedestrian training, CNN or transformer benchmarks were used.

Adapted from [Muhammad Bilal Butt's Lab 14](https://github.com/TheBilalButt/Computer-Vision-Labs/tree/main/lab%2014).
## Assessment Questions

<details><summary>Why can NMS erase a real neighbor?</summary>

NMS compares predictions to each other. Two different targets can have overlapping boxes above the cutoff. DETR uses Hungarian assignment during training to pair each reference with one query. Unmatched queries learn the no-object class. Standard inference reads the predicted set without Hungarian matching or greedy NMS. Crowded targets can still be missed.

</details>

<details><summary>Why use a feature pyramid for tiny targets?</summary>

An image pyramid repeats feature extraction across resized inputs. Work grows with their total pixel count. An FPN shares a backbone and combines deep semantic features with finer spatial maps through lateral connections. Fine maps help localize small boundaries, although detail lost during early downsampling cannot always be recovered.

</details>

<details><summary>How would you balance missed targets and glare alarms?</summary>

On validation data, choose the highest sensitivity that meets a predefined false-alarm budget per frame. Check tiny targets and glare-heavy frames separately. Mine difficult glare negatives and tune focal loss weighting to reduce the influence of easy backgrounds. CIoU penalizes poor overlap, center displacement and aspect mismatch. It improves localization supervision but does not set the alarm threshold. Freeze the cutoff before independent evaluation.

</details>



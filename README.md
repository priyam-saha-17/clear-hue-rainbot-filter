# Clear Hue: RAINBOT colour filter (SDL Filter Challenge 3.4)

A camera filter for the RAINBOT self-driving lab. It takes a phone photo of the 24-well plate and returns a corrected photo plus the wells it doesn't trust. Leaderboard score: **2.70** (lower is better; raw camera 14.4, starter filter 9.8).

## How it works

`correct(image, info)` in [filter.py](filter.py) runs four steps, in under 0.5 s per photo on a CPU.

1. **Flag spoiled wells.** For each well, [wellfeat.py](wellfeat.py) computes 37 measurements of the well circle, such as the share of near-white pixels (glare), dark pixels (shadow), centre-versus-rim difference (pipette tip), yellowish pixels (watermark text) and colour spread. A gradient-boosted tree classifier ([flags.onnx](flags.onnx)) turns them into a probability; wells above 0.5 are flagged.
2. **Undo the light using the white plastic.** The plastic is sampled at 53 spots between the wells. Per colour channel, a gain plus a left-right and top-bottom gradient is fitted in log space, rejecting outlier spots, and applied to the whole photo. This maps the plastic back to its good-light colour and removes colour casts and uneven light.
3. **Learned tone correction.** The plastic fixes the gain but not contrast: at night dark paints dim much more than the plastic, and the leaderboard's light also changes the gamma. An average of 5 bagged sets of six gradient-boosted tree regressors (`tone_b*_*.onnx`) predicts a per-channel gain and contrast (gamma about the plastic colour) from 30 light descriptors of the photo: plate brightness percentiles, the plastic colour and the fitted light field.
4. **Lightness-weighted colour compression.** In CIELAB, lightness is pulled toward a neutral point: 59% for dark colours (L* ≤ 30), easing to 36% for light ones (L* ≥ 80), while colour (a*, b*) is pulled only 3%. The leftover light error sits mostly in the lightness of dark paints, while recipes differ mostly in colour, so this shrinks errors while keeping about 87% of the difference between recipes (85% required).

## Training

- **Spoiled-well detector.** The organisers' leaderboard code (`scoring.new_light`, `scoring.add_anomalies`) was run on all 435 challenge photos to add random light and paint glare, shadows, smudges, text and pipette tips on random wells, with labels. The real hand-in-frame photo is labelled too. About 21,000 wells for training and 10,000 for validation (precision 99.8%, recall 99.7%). Scripts: [training/make_training_data.py](training/make_training_data.py), [training/train_flagger.py](training/train_flagger.py).
- **Tone model.** Each photo was relit with 24 rounds of leaderboard-style random light. For each relit photo, the best per-channel gain and contrast that bring every liquid back to its own colour is the training target. Scripts: [training/make_tone_data.py](training/make_tone_data.py), [training/tone_targets.py](training/tone_targets.py), [training/fit_tone_model.py](training/fit_tone_model.py), [training/export_tone_model.py](training/export_tone_model.py).
- **Overfitting check.** Every change was tested on a whole run the model never saw (leave-one-run-out). The tone model still gains about 0.7 points there, so it learns light rather than memorising these photos; its gain on the leaderboard is larger because the leaderboard reuses the same runs.

## Results (local `evaluate.py --hard`, mean of 6 unseen random lights)

| Score | Match | Stable | Kept | Flags F1 |
|---|---|---|---|---|
| 2.87 | ~1.6 | ~2.3 | 87% | 0.99 |

## Run it

```bash
git clone https://github.com/souhilsid/SDL-Filter-Challenge
cd SDL-Filter-Challenge && pip install -r requirements.txt onnxruntime
python evaluate.py /path/to/this/repo --hard
```

The upload is [submissions/rainbot_filter_v5.zip](submissions/rainbot_filter_v5.zip): `filter.py`, `wellfeat.py`, `flags.onnx` and the 30 `tone_b*_*.onnx` files. Older versions are kept on the other branches.

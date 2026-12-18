# Clear Hue: RAINBOT colour filter (SDL Filter Challenge 3.4)

A camera filter for the RAINBOT self-driving lab. It takes a phone photo of the 24-well plate and returns a corrected photo plus the wells it doesn't trust.

## How it works

`correct(image, info)` in [filter.py](filter.py) runs three steps.

1. **Flag spoiled wells.** For each well, [wellfeat.py](wellfeat.py) computes 37 measurements of the well circle. They include the share of near-white pixels (glare), the share of dark pixels (shadow), how much the centre differs from the rim (pipette tip), the share of yellowish pixels (watermark text) and the colour spread. A gradient-boosted tree classifier ([flags.onnx](flags.onnx)) turns them into a probability, and wells above 0.5 are flagged.
2. **Undo the light using the white plastic.** The bare plastic is sampled at 53 spots between the wells. For each colour channel, a gain plus a left-right and top-bottom gradient is fitted in log space, with outlier spots rejected. This maps the plastic back to its good-light colour, and the same correction is applied to the whole photo. It removes colour casts and uneven light across the plate.
3. **Learned tone correction.** The plastic fixes the gain, but not contrast: at night, dark paints dim much more than the white plastic, and the leaderboard also changes the gamma. An average of 5 bagged sets of six small gradient-boosted tree regressors (`tone_b*_*.onnx`) predict a per-channel gain and contrast (gamma about the plastic colour) from 30 light descriptors of the photo: plate brightness percentiles, the plastic colour and the fitted light field. Training targets are the best per-photo gain and contrast that bring every liquid back to its own colour, computed on 24 rounds of leaderboard-style random light over all photos.
4. **Gentle colour compression.** In CIELAB, lightness is pulled toward a neutral point: 59% for dark colours (L* ≤ 30), easing to 36% for light ones (L* ≥ 80), while colour (a*, b*) is pulled only 3%. The leftover light error sits mostly in the lightness of dark paints, while recipes differ mostly in colour, so this shrinks errors while keeping about 87% of the colour difference between different recipes; the challenge needs 85%. The three numbers were chosen by a search on held-out lighting.

## How the detector was trained

- **Data.** The organisers' leaderboard code (`scoring.new_light`, `scoring.add_anomalies`) was run on all 435 challenge photos. It adds random light and paints glare, shadows, smudges, text and pipette tips on random wells, and returns which wells it hit. The real hand-in-frame anomaly from the lab photos is labelled too.
- **Training set.** About 21,000 wells from 2 random rounds. **Validation set.** About 10,000 wells from a new random round. Precision was 99.8% and recall 99.7%.
- **Model.** scikit-learn `HistGradientBoostingClassifier`, exported to ONNX with `skl2onnx`, so the filter only needs `onnxruntime`.
- **Scripts.** [training/make_training_data.py](training/make_training_data.py) and [training/train_flagger.py](training/train_flagger.py).

## Results (local, `evaluate.py --hard`, mean of seeds 101 to 103, lower is better)

| Filter | Score |
|---|---|
| Camera as is | 14.6 |
| Starter filter | 7.6 |
| + spoiled-well detector | 5.9 |
| + gain and gradient from the plastic, colour compression (v2, leaderboard 4.89) | 5.4 |
| + learned tone correction (v3, leaderboard 3.10) | 3.6 |
| + bagged tone model, lightness-weighted compression (v4, leaderboard 2.92) | 3.1 |
| + brightness-dependent compression (v5, this branch) | 2.9 |

## Run it

```bash
git clone https://github.com/souhilsid/SDL-Filter-Challenge
cd SDL-Filter-Challenge && pip install -r requirements.txt onnxruntime
python evaluate.py /path/to/this/repo --hard
```

To upload, zip `filter.py`, `wellfeat.py`, `flags.onnx` and the 30 `tone_b*_*.onnx` files together.

Honest note: when the tone model is tested on a whole run it never saw (leave-one-run-out), it still gains about 0.9 points over v2. The rest of its gain on these photos comes from having seen the same runs, so it may be smaller on the live robot.

To retrain the detector, set `CHALLENGE_REPO` to your clone of the challenge repo, then run `python training/make_training_data.py 11,12 tr.npz`, then `python training/make_training_data.py 99 te.npz`, then `python training/train_flagger.py`. Convert the model to ONNX with `skl2onnx`.

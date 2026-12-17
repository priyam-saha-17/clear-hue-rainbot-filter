# Clear Hue: RAINBOT colour filter (SDL Filter Challenge 3.4)

A camera filter for the RAINBOT self-driving lab. It takes a phone photo of the 24-well plate and returns a corrected photo plus the wells it doesn't trust.

## How it works

`correct(image, info)` in [filter.py](filter.py) runs three steps.

1. **Flag spoiled wells.** For each well, [wellfeat.py](wellfeat.py) computes 37 measurements of the well circle. They include the share of near-white pixels (glare), the share of dark pixels (shadow), how much the centre differs from the rim (pipette tip), the share of yellowish pixels (watermark text) and the colour spread. A gradient-boosted tree classifier ([flags.onnx](flags.onnx)) turns them into a probability, and wells above 0.5 are flagged.
2. **Undo the light using the white plastic.** The bare plastic is sampled at 53 spots between the wells. For each colour channel, a gain plus a left-right and top-bottom gradient is fitted in log space, with outlier spots rejected. This maps the plastic back to its good-light colour, and the same correction is applied to the whole photo. It removes colour casts and uneven light across the plate.
3. **Gentle colour compression.** Colours are pulled 18% toward a neutral point in CIELAB, which shrinks leftover light errors. About 91% of the colour difference between different recipes is kept; the challenge needs 85%.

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
| + gain and gradient from the plastic, colour compression (this repo) | 5.4 |

## Run it

```bash
git clone https://github.com/souhilsid/SDL-Filter-Challenge
cd SDL-Filter-Challenge && pip install -r requirements.txt onnxruntime
python evaluate.py /path/to/this/repo --hard
```

To upload, zip `filter.py`, `wellfeat.py` and `flags.onnx` together.

To retrain the detector, set `CHALLENGE_REPO` to your clone of the challenge repo, then run `python training/make_training_data.py 11,12 tr.npz`, then `python training/make_training_data.py 99 te.npz`, then `python training/train_flagger.py`. Convert the model to ONNX with `skl2onnx`.

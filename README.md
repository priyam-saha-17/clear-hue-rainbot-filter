# Clear Hue: RAINBOT colour filter

Team Clear Hue's entry to **Microscopy Hackathon 3**, Challenge 3.4: SDL Filter Challenge ([challenge repo](https://github.com/souhilsid/SDL-Filter-Challenge), [hackathon site](https://kaliningroup.github.io/mic_hackathon_3/)).

A camera filter for the RAINBOT self-driving lab. It takes a phone photo of the 24-well plate and returns a corrected photo plus the wells it doesn't trust. Leaderboard score: **2.70** (lower is better; raw camera 14.4, starter filter 9.8).

## Project summary

The 2-page submission summary explains the problem, the filter's architecture and the results for a general reader: [docs/summary.pdf](docs/summary.pdf) (also as [Markdown](docs/summary.md)).

![Filter architecture](docs/architecture.png)

## How it works

`correct(image, info)` in [filter/filter.py](filter/filter.py) runs four steps, in under 0.5 s per photo on a CPU.

1. **Flag spoiled wells.** For each well, [filter/wellfeat.py](filter/wellfeat.py) computes 37 measurements of the well circle, such as the share of near-white pixels (glare), dark pixels (shadow), centre-versus-rim difference (pipette tip), yellowish pixels (watermark text) and colour spread. A gradient-boosted tree classifier ([filter/models/flags.onnx](filter/models/flags.onnx)) turns them into a probability; wells above 0.5 are flagged.
2. **Undo the light using the white plastic.** The plastic is sampled at 53 spots between the wells. Per colour channel, a gain plus a left-right and top-bottom gradient is fitted in log space, rejecting outlier spots, and applied to the whole photo. This maps the plastic back to its good-light colour and removes colour casts and uneven light.
3. **Learned tone correction.** The plastic fixes the gain but not contrast: at night dark paints dim much more than the plastic, and the leaderboard's light also changes the gamma. An average of 5 bagged sets of six gradient-boosted tree regressors (`filter/models/tone_b*_*.onnx`) predicts a per-channel gain and contrast (gamma about the plastic colour) from 30 light descriptors of the photo: plate brightness percentiles, the plastic colour and the fitted light field.
4. **Lightness-weighted colour compression.** In CIELAB, lightness is pulled toward a neutral point: 59% for dark colours (L* ≤ 30), easing to 36% for light ones (L* ≥ 80), while colour (a*, b*) is pulled only 3%. The leftover light error sits mostly in the lightness of dark paints, while recipes differ mostly in colour, so this shrinks errors while keeping about 87% of the difference between recipes (85% required).

## Repository layout

```
filter/              the filter the leaderboard runs
  filter.py          correct(image, info)
  wellfeat.py        per-well features for the spoiled-well detector
  models/            flags.onnx and the 30 tone_b*_*.onnx models
training/            rebuilds every model in filter/models (run_all.sh runs the steps in order)
  common.py          paths: CHALLENGE_REPO, WORK_DIR, MODELS_DIR
  1_cache_images.py  2_make_flag_data.py  3_train_flagger.py
  4_make_tone_data.py  5_tone_targets.py  6_train_tone_model.py
scripts/package.py   builds the upload zip from filter/
submissions/         rainbot_filter_v5.zip, the file uploaded to the leaderboard
```

## Training

All of it is reproducible with [training/run_all.sh](training/run_all.sh) (steps 1 to 6 below).

- **Spoiled-well detector.** The organisers' leaderboard code (`scoring.new_light`, `scoring.add_anomalies`) was run on all 435 challenge photos to add random light and paint glare, shadows, smudges, text and pipette tips on random wells, with labels. The real hand-in-frame photo is labelled too. About 21,000 wells for training and 10,000 for validation (precision 99.8%, recall 99.7%).
- **Tone model.** Each photo was relit with 24 rounds of leaderboard-style random light. For each relit photo, the best per-channel gain and contrast that bring every liquid back to its own colour is the training target.
- **Overfitting check.** Every change was tested on a whole run the model never saw (leave-one-run-out). The tone model still gains about 0.7 points there, so it learns light rather than memorising these photos; its gain on the leaderboard is larger because the leaderboard reuses the same runs.

## Results (local `evaluate.py --hard`, mean of 6 unseen random lights)

| Score | Match | Stable | Kept | Flags F1 |
|---|---|---|---|---|
| 2.87 | ~1.6 | ~2.3 | 87% | 0.99 |

## Run it

```bash
git clone https://github.com/souhilsid/SDL-Filter-Challenge
pip install -r requirements.txt
cd SDL-Filter-Challenge && python evaluate.py /path/to/this/repo/filter --hard    # score the filter
python /path/to/this/repo/scripts/package.py my_upload.zip                        # build an upload zip
CHALLENGE_REPO=$PWD bash /path/to/this/repo/training/run_all.sh                   # retrain every model (~15 min)
```

The uploaded file is [submissions/rainbot_filter_v5.zip](submissions/rainbot_filter_v5.zip). It holds the same code and models with all files at the top level (a zip built by `package.py` puts the models in `models/` instead; both load the same way and score the same). Older versions are kept on the other branches.

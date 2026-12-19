# Clear Hue: a light-proof colour filter for RAINBOT

Microscopy Hackathon 3, Challenge 3.4 (SDL Filter Challenge) · Team Clear Hue · Dec 19, 2026

Code: [github.com/priyam-saha-17/clear-hue-rainbot-filter, commit 208873c](https://github.com/priyam-saha-17/clear-hue-rainbot-filter/tree/208873c) · Final leaderboard score: **2.70** (third place)

## Summary

This entry is a camera filter for RAINBOT, a robot that mixes paints and judges the results from phone photos. Changing room light makes the same paint photograph as a different colour, and that misleads the robot. The filter corrects each photo using the white plastic of the plate as a built-in reference, adds two small machine-learning models for the parts that physics alone cannot fix, and flags wells that should not be trusted. On the challenge leaderboard it brought the score down from 14.4 for the raw camera and 9.8 for the organisers’ starter filter to 2.70.

## The problem

RAINBOT is a self-driving lab, which means it plans and runs its own experiments. In each round it mixes paints into a plastic plate with 24 wells, takes a photo with a phone, reads the colour of every well and passes those colours to an optimiser that decides which recipe to try next. Everything depends on the camera reading colours honestly.

In practice it does not. The colour a camera records depends as much on the light as on the paint, so daylight through a window, a lamp at night or a shadow from the robot arm all shift the readings. In the organisers’ three recorded runs the robot did mix the exact target recipe, yet the camera reported it as 3.5 to 7 colour units away, so the optimiser kept searching elsewhere. Individual wells are also spoiled now and then by glare, shadows, a hand in the frame, the camera’s date stamp or a pipette tip.

The challenge asks for a filter that takes each photo and returns a corrected photo, whose colours no longer depend on the light, along with a list of wells that should not be trusted.

To score a filter, the organisers relight the test photos with random colour casts, brightness changes and uneven light, plant random spoilers, and measure four things. Colour differences are given in ΔE00, a standard unit in which a difference of about 1 is the smallest a person can notice.

| Measure | What it means | Aim |
| --- | --- | --- |
| Match | How close the target recipe reads to its reference wells | As low as possible |
| Stable | How far the same paint’s reading moves when the light changes | As low as possible |
| Kept | How much of the real difference between paints survives the filter | At least 85% |
| Flags | How well spoiled wells are caught (F1 score, where 1 is perfect) | As high as possible |

The final score is Match plus half of Stable, with penalties if Kept falls under 85% or if flags are missed or wrong. Lower is better. The Kept rule is there so that a filter cannot win by turning every well the same grey.

## How the filter works

![Filter architecture: every photo passes four steps, then comes out corrected and flagged](architecture.png)

The filter makes four passes over each photo and finishes in under half a second on an ordinary laptop processor.

The first pass looks for wells that cannot be trusted. Each well is described by 37 simple measurements, for example how much of it is close to pure white (glare), how much is very dark (shadow), how much is yellow (the date stamp) and how much the centre differs from the rim (a pipette tip). A gradient-boosted tree model, which combines many small decision trees, turns those numbers into the chance that the well is spoiled. It learned from about 31,000 example wells, produced by running the organisers’ own spoiler generator over all 435 available photos.

The second pass corrects the light itself, and it rests on one simple fact: the plastic between the wells is always the same white, so any change in its colour must come from the light. The plastic is sampled at 53 points, points spoiled by shadows or text are thrown out, and a correction is fitted for each colour channel, including the way light often grows brighter from one side of the plate to the other. Once the plastic is white again everywhere, colour casts and uneven lighting are largely gone.

The third pass deals with what the plastic cannot reveal. Light does not affect all colours equally. In dim light, dark paints lose far more than white plastic does, so the second pass alone leaves dark colours too dark. A tone model reads 30 clues about the lighting in the photo, such as how bright and how tinted the plastic is, and predicts an extra brightness and contrast adjustment for each channel. It is built from 30 small tree models whose answers are averaged, which keeps it steady on photos it has never seen.

The last pass pulls colours slightly toward neutral grey, working in CIELAB, a colour space designed to match human vision. Most of the remaining error sits in the lightness of dark paints, while different recipes differ mainly in hue, so the pull acts mostly on lightness and more strongly on dark colours. This shrinks the leftover error while keeping 87% of the real difference between recipes, comfortably above the 85% rule.

## Results

The filter went through five versions before the final submission.

| Filter | Leaderboard score |
| --- | --- |
| Raw camera, no filter | 14.4 |
| Organisers’ starter filter | 9.8 |
| Clear Hue v1 | 5.66 |
| Clear Hue v2 (spoiler detector, plastic correction, compression) | 4.89 |
| Clear Hue v3 (adds the tone model) | 3.10 |
| Clear Hue v4 | 2.92 |
| **Clear Hue v5 (final)** | **2.70** |

The final version scored Match 1.49, Stable 2.32, Kept 87% and Flags F1 0.97. The organisers’ own reference wells for a single recipe differ from each other by 1.4 to 1.8 units, so a Match of 1.49 is already close to the floor.

## Making sure it generalises

A filter can look good simply by memorising the photos it was tuned on, and that would be of no use on the live robot. Two checks guarded against this. The models were retrained six times, each time with one complete set of photos held back, and were judged only on the held-back set. The filter was also tested under random lighting that had never been used in training. The final version averaged 2.87 in these checks and 2.70 on the leaderboard, so the checks turned out slightly harsher than the real test. Ideas that only helped on familiar photos were dropped, however good they looked.

## What did not work

Several ideas were tried and set aside. A separate model for each well and a small neural network on well images both did well on known photos and worse on new ones. Attempts to recover plastic that is overexposed in very bright light, and to sample the plastic more densely, made the score worse. A learned camera response curve and a per-position brightness map gave no consistent gain. A stronger version of the final compression reached 2.65, but it kept exactly 85% of the recipe differences and left no margin on new photos, so the safer 2.70 version was submitted.

## Next steps

Nothing in the filter depends on particular paints or particular photos. It relies on the white plastic, general lighting clues and a spoiler detector, all of which carry over to new runs. The largest remaining error is contrast in very dim light. A small grey or black patch fixed to the robot deck would give the filter a second reference point and should let it correct that directly.

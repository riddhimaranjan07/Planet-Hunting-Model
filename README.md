# Finding Exoplanets in Star Brightness Data

A small machine learning project that looks at how a star's brightness changes over time and guesses whether the star has a planet going around it.

When a planet passes in front of its star, the star gets very slightly dimmer for a few hours. A graph of brightness over time (a light curve) then shows a small dip. If the planet keeps orbiting, the dip repeats. This project tries to teach a model to spot stars that have those dips.

I built this as a beginner, learning as I went, so I've tried to be honest about what works and what doesn't. See Limitations below.

## Data

- Kaggle dataset: [Exoplanet Hunting in Deep Space](https://www.kaggle.com/keplersmachines/kepler-labelled-time-series-data), NASA Kepler telescope data, already labelled.
- 5,657 stars in total, 42 of them with a confirmed planet (about 0.7%). Each star has 3,197 brightness readings, taken roughly 30 minutes apart.
- The data is not included in this repo. Download `exoTrain.csv.zip` and `exoTest.csv.zip` from Kaggle and put them next to the notebook.
- The original test file has only 5 planet stars, which is too few to judge anything. I joined the two files and made my own 80/20 split (stratified, `random_state=42`). That gives 34 planet stars for training and 8 for testing.

## How I cleaned the data

Raw light curves have three problems, so each star goes through three steps (the `clean()` function in the notebook):

1. **Slow drift.** Brightness slowly rises and falls for reasons that have nothing to do with planets. I estimate the drift with a moving median (101 readings) and subtract it. A median is used instead of an average so a dip doesn't bend the drift line.
2. **Different scales.** Each star is divided by its own spread, so every star is measured in the same units.
3. **Upward spikes.** Planets make stars dimmer, never brighter, so I cap big upward spikes at 4 and leave the dips alone.

No readings are deleted. Every cleaned curve still has 3,197 readings.

## Models

All models weight planet stars more heavily (`class_weight`), because planets are so rare that a model can score 99% accuracy by always saying "no planet".

- **Logistic regression, raw:** looks at the 3,197 cleaned readings of each star.
- **Logistic regression, features (scaled and unscaled):** looks at 10 summary numbers per star.
- **Random forest, features:** the same 10 numbers.
- **Random forest, smoothed:** the same 10 numbers, taken from curves smoothed over 5 readings.

The 10 features: deepest dip, overall wobble, skew, number of readings below -3, number below -2, average of the 10 lowest readings, and four that I designed myself from the dips (widest dip, typical dip width, typical dip depth, spread of dip depths). The dip features find the deepest dip, measure its width at half depth, erase it, and repeat 5 times.

## Results on stars the models never saw

The test set has only 8 planet stars (1,132 stars in total), so every number below is rough: one star changes recall by 12.5 points.

I use average precision to compare models, because it only looks at how well a model ranks the stars (are planets near the top?) and doesn't depend on the cut-off. A model guessing at random scores about 0.007.

| Model | Cut-off | Planets caught (of 8) | Stars flagged | Average precision |
|---|---|---|---|---|
| Logistic regression, raw | 0.6 | 4 | 5 | 0.611 |
| Logistic regression, features | 0.5 | 6 | 265 | 0.022 |
| Random forest, features | 0.5 | 0 | 0 | 0.013 |
| Random forest, features | 0.001 | 5 | 399 | 0.013 |
| Random forest, smoothed | 0.0001 | 6 | 386 | 0.025 |

The raw logistic regression is clearly the best at ranking. The feature models catch more planets only by flagging a lot of normal stars (about 44 or more checks for each planet found). Scaling the features made no difference to the logistic regression. The forest needed a very low cut-off to flag anything, since its probabilities are all small. Smoothing the curves helped the forest a little, so I treat it as an experiment and left it out of the main cleaning. I also tried it on the raw logistic regression, but that run is not in the final notebook, so I'm not reporting its numbers. Counting how many stars someone would have to check for each planet found (stars flagged divided by planets caught) gives about 1.3 for the raw model, 44 for the feature logistic regression, 80 for the forest at the 0.001 cut-off, and 64 for the smoothed forest.

## Trying it on new stars

I downloaded three Kepler stars with known planets (Kepler-5, 6 and 7) directly from NASA with lightkurve and scored them with each model. These come from a different source than the Kaggle file.

| Model | Result |
|---|---|
| Logistic regression, raw | Kepler-5: 0.74, Kepler-7: 0.14, Kepler-6: 0.00 |
| Logistic regression, features (scaled) | Kepler-5: 1.0, Kepler-6: 0.99, Kepler-7: 0.99 (the score saturates, so it cannot tell the stars apart) |
| Random forest, features | Kepler-5: 0.04, Kepler-6: 0.34, Kepler-7: 0.28 (Kepler-6 and Kepler-7 are above the 99th percentile of normal Kaggle stars) |
| Random forest, smoothed | Kepler-5: 0.29, Kepler-6: 0.35, Kepler-7: 0.50 |

The raw model flagged one of the three and gave 0.0 to Kepler-6, even though its cleaned curve shows about 18 very deep, evenly spaced dips. My guess is that the raw model learned things specific to the Kaggle data (for example, where in the curve dips happen) and doesn't carry over to a different source. The feature models describe dips without caring where they are. The random forests gave the three stars scores far above a typical normal Kaggle star, while the scaled logistic regression just saturated at about 1.0, so I only trust the forests here. All three stars were scored on their first 3,197 readings, the same length as the training curves. Kepler-5 shows the difference between the models best: the raw model flagged it (0.74) and the unsmoothed forest barely noticed it (0.04), while the smoothed forest gave it 0.29. That points to smoothing helping on this star, but with only three stars I can't say more than that.

Compared with the normal stars in the Kaggle test set, the unsmoothed forest's 0.34 and 0.28 are above the 99th percentile (0.113) and its 0.04 is above about 94%. The smoothed forest's 0.29 is higher than all but 1 of the 1,124 normal test stars (0.09%), and its 0.35 and 0.50 are higher than every one of them. These scores are also higher than any real planet star in the Kaggle test set got from that model, so they say "this looks like a very strong planet signal" and shouldn't be read as the chance of a planet.

I also scored 9 random Kepler stars with no known planets, found by searching near KIC 3746401 (IDs: 3746401, 3544121, 3543254, 3746960, 3644403, 3544900, 3746976, 3953916, 3645811). The forest gave them 0.00 to 0.02, the smoothed forest 0.00 to 0.03, the raw logistic regression 0.00 for all of them, and the scaled logistic regression 0.14 to 0.70. For both forests, every control scores below every planet host. The scaled logistic regression also keeps them apart, but one control scored 0.70. The first control (KIC 3746401) was scored in an earlier run (raw logistic regression 0.00, forest 0.01, smoothed forest 0.00, scaled logistic regression 0.46) and isn't in the notebook's saved output.

## Limitations

- Only 8 planet stars in the test set. I haven't done cross-validation, so the numbers could move a lot.
- I picked some cut-offs after looking at test results, which makes the test scores a little too flattering.
- Only three planet hosts and nine control stars, and the controls all come from one patch of sky. The controls are quiet ordinary stars and the planet hosts have very deep dips, so these are easy cases. Small planets were tested on 7 stars and the models mostly can't see them (see the log). Four eclipsing binaries were tested and they can still fool the models: the logistic regressions flagged one of them, and both forests scored another at 0.08.
- Some features are counts (readings below -3), and counts grow with the length of the curve, so every new star is cut to its first 3,197 readings. Kepler-5, 6 and 7 are big planets on short orbits, which are the easiest kind to see, so these scores don't show that the model works on small or faint planets.
- The Kaggle data adds confirmed planets from other Kepler campaigns, so the raw model might be learning differences between campaigns and not planet dips.

## What I'd do next

1. Cross-validation over all 42 planets for the best models.
2. More eclipsing binaries, and ways to catch small planets, which the models mostly miss right now.
3. Try the BLS periodogram (the classic way astronomers find repeating dips) and compare it with the models.
4. Test smoothing as a proper cleaning step for every model.

## How to run

Install the packages with `pip install -r requirements.txt`. Put `exoTrain.csv.zip` and `exoTest.csv.zip` next to `Exoplanet.ipynb` and run the cells from top to bottom. Downloading the Kepler stars needs an internet connection and takes a couple of minutes.

Note: the saved outputs of the cells that download NASA data (new stars, control stars, small and medium planets, binaries) come from an earlier run of the same code, because NASA's MAST servers were down during the final run. Everything else was run fresh.

## Experiment log (running notes, updated 26 Dec 2026)

Every comparison I've run, in one place, so the numbers don't get lost. Average precision (AP) is the cut-off-free ranking score. Random guessing scores about 0.007. A few rows (the cut-off tries on the raw model, scaling, and the 6 versus 10 features check) were quick checks that are not saved as cells in the final notebook.

| Experiment | What I did | Result |
|---|---|---|
| Cut-off, raw logistic regression | Tried 0.5 up to 0.9 | 0.5 to 0.8 gave about the same result (4 of 8 caught, 1 false alarm at 0.6). At 0.9: 3 caught, 0 false alarms. Its probabilities sit close to 0 or 1, so the cut-off barely matters |
| Scaling the features | StandardScaler before logistic regression | No change in the confusion matrix |
| 4 extra dip features | Went from 6 to 10 features | One fewer false alarm, nothing else changed |
| Forest probabilities | Looked at what the forest gives each star | Planets got 0 to 0.04, normal stars 0.008 on average, highest score 0.453, so the default 0.5 cut-off flags nothing. AP 0.013 |
| Forest at a low cut-off | Cut-off 0.001 | 5 planets caught, 394 false alarms (399 flagged, about 80 checks per planet found) |
| Smoothing, forest | Average of 5 neighbouring readings before the features | AP 0.013 to 0.025. At cut-off 0.0001: 6 caught, 380 false alarms |
| Smoothing, raw logistic regression | Same smoothing on the 3,193 readings | Tried once, but that run is not in the final notebook, so the numbers are not reported here. Smoothing stays out of the main cleaning |
| Kepler-5, 6, 7: first tries | Stretched the curve to 3,197 readings, then used one quarter, then the full stitched curve | Stretching made the dips 7 times too wide and gave about 0. The full curve (about 25,000 readings) inflated the count features and gave meaningless scores. Fixed by using the first 3,197 readings |
| Kepler-5, 6, 7: final scores | First 3,197 readings, same cleaning | Table above. Raw model flags only Kepler-5. Forests rank all three far above normal Kaggle stars. Scaled logistic regression saturates near 1.0 |
| Control stars | Random Kepler stars with no known planets, scored with every model | 9 controls (IDs in the new-stars section). Forest 0.00 to 0.02, smoothed forest 0.00 to 0.03, raw logistic regression 0.00 for all, scaled logistic regression 0.14 to 0.70. Both forests keep every control below every planet host. All controls come from one patch of sky and are easy cases |
| Cross-validation | Test on all 42 planets, not just 8 | Skipped for now. The test set has only 8 planets, so the Kaggle numbers stay rough |
| Harder cases: small planets and an odd star | Scored Kepler-10, 20, 37, 62, 186, 22, 452 and KIC 8462852 (first 3,197 readings, same cleaning) | Raw logistic regression gave 0.00 to 0.02 to all of them. Forest: only Kepler-186 (0.08) is above the highest control (0.02). Smoothed forest: only Kepler-20 (0.09) is above the highest control (0.03). Scaled logistic regression overlaps the controls (0.05 to 0.80) and gave 0.94 to KIC 8462852, which has no confirmed planet. Kepler-22 and Kepler-452 have orbits longer than the 65-day window, so they probably show no transit there and can't be judged. The models mostly miss small planets |
| Eclipsing binaries | First list of 8 stars | First list: all 8 skipped, only 2 quarters of data. Second list (5 stars, 1 skipped for having only 3 quarters): KIC 3832716 got 0.81 from the raw logistic regression and 1.00 from the scaled one (false alarms), while both forests gave it 0.01 to 0.02. KIC 7118545 got 0.08 from both forests, above the controls (0.02 and 0.03). KIC 11619964 and KIC 9532219 looked like controls for the forests (0.00 to 0.02). Binaries can still fool the models |
| Medium planets | Scored Kepler-4, 11 and 18 (first 3,197 readings, same cleaning) | Raw logistic regression: 0.00 for all three. Smoothed forest: caught Kepler-4 (0.24) and Kepler-11 (0.17), missed Kepler-18 (0.01). Forest: only Kepler-4 (0.06). Scaled logistic regression: 0.87 to 1.00 for all three, but it also gave 1.00 to a binary star. The smoothed forest is the most useful model on these harder stars |

# KuaiRand development run

The development run of the first test in [`docs/framework.md`](../framework.md), on the 1,000 viewers of KuaiRand-1K. KuaiRand-27K was not downloaded or read. This file is written by `python -m harness.kuairand dev`; do not edit it by hand.

**Every effect estimate below is exploratory.** The development viewers are where choices get made; nothing here confirms or rejects a hypothesis.

Code: `fb40406`. Seed 0. 1,000 bootstrap resamples of viewers.

## Summary

| Gate | Number | Needed | Result |
| --- | --- | --- | --- |
| 0 Data: captions | 85.8% of history videos have caption or cover text | at least 90% | **fail** |
| 0 Data: screen | 100.0% of random rows sit in tabs that fit neither screen rule | at most 5% | **fail** |
| 0 Data: viewer ids | the dataset page says all versions share user and video indices; not checked against 27K | identifiable | pass |
| 1 Separation | rank correlation of step and nearby exposure = -0.720 | at most 0.8 in absolute value | pass |
| 2 Coverage | fewest rows in any step bin of any third = 59 | at least 50 | pass |
| 3 Placebo | 2 of 8 intervals exclude zero with shuffled embeddings | 0 | **fail** |
| 4 Power | a planted 0.5 SD shift is found in 0% of simulated confirmatory samples when the best step shrinks with nearby exposure and 0% when it grows (peak slope 0.088 log-odds per SD) | at least 80% in both directions | **fail** |
| 4 Power: false alarms | up to 37% of samples read movement when the planted peak stays put (measurable only at slope 0.500) | at most 10% (this project's line) | **fail** |

- Embedding model chosen: **bge-m3** (`BAAI/bge-m3`), by held-out AUC of the content-only probe.
- Rows analysed: 42,631 random exposures from 1,000 viewers and 7,326 videos. Stay rate 36.3%.
- H2 (exploratory): familiar wins: staying only falls as the step grows. No middle peak in either third. Pooled slope of step -0.112 log-odds per SD, and -0.030 with nearby exposure in the model.
- H1 (exploratory): own history beats another viewer's history (held-out log-loss difference 0.00149, 95% interval 0.00114 to 0.00187).
- H5 (exploratory): recent similarity coefficient 0.019, not a supported wear-out effect.
- H7 (exploratory): the scores add held-out prediction over the baseline (log-loss gain 0.00081, AUC gain 0.0009).

**Gates that failed: 0 Data: captions, 0 Data: screen, 3 Placebo, 4 Power, 4 Power: false alarms.** The framework gives a stopping point only for Gate 1 (H2 is dropped) and a label for Gate 4 (underpowered). For the others it does not say what follows. Read as written, the confirmatory run should not start until Aru has decided on each failed gate; the notes below propose a change for each.

One thing to know before reading any effect: 94% of the variance of step lies between videos and 3% between viewers. With histories this long, step is close to a property of the video. See Gate 1.

## Data and drops

- Log rows read: 11,654,852 exposures, 1,000 viewers, 4,371,868 distinct videos.
- Random-exposure rows: 43,027.
- Dropped because the viewer had already been shown the video: **29**.
- Dropped because the history held fewer than 30 videos: **9**.
- Kept by the framework's two rules: 42,989.
- Not scorable, a drop the framework does not name: 358 rows whose own video has no caption or cover text, and 0 rows with fewer than 30 history videos that have text.
- Analysed: 42,631. Median history: 7,784 videos shown, 6,940 of them with text.

## Gate 0: data

**Captions: fail.** 85.8% of the 4,371,868 videos in the logs have caption or cover text (89.8% of exposures; 99.2% of the 7,388 random-pool videos). 100.0% have a line in the captions file at all. 18,866 lines were broken at a comma inside the caption and were repaired (see `embed_text.load_captions`).

**Screen: fail.** The rule was fixed before the data was opened: a tab is full-screen if `is_click` equals the dataset page's valid-play formula in at least 99% of its rows, and a grid if at most 1% of untapped rows show play time. No tab that holds random rows meets the full-screen rule, so the split is not clean and, as the framework says, the test uses the random rows of every tab. See note 3 below.

| Tab | Exposures | Random rows | `is_click` equals valid-play rule | Untapped rows with play time | Reads as |
| --- | --- | --- | --- | --- | --- |
| 0 | 2,404,831 | 0 | 84.9% | 0.0% | grid |
| 1 | 7,760,232 | 42,636 | 93.5% | 98.4% | mixed |
| 2 | 402,366 | 73 | 92.2% | 98.8% | mixed |
| 3 | 37,381 | 0 | 93.4% | 0.1% | grid |
| 4 | 895,385 | 0 | 97.2% | 92.1% | mixed |
| 5 | 8,389 | 0 | 97.6% | 99.9% | mixed |
| 6 | 92,786 | 0 | 97.1% | 99.9% | mixed |
| 7 | 3,833 | 0 | 84.7% | 34.3% | mixed |
| 8 | 17,430 | 0 | 98.7% | 0.0% | grid |
| 9 | 1,911 | 0 | 47.5% | 0.0% | grid |
| 10 | 952 | 0 | 78.2% | 0.0% | grid |
| 11 | 17,872 | 303 | 89.6% | 9.7% | mixed |
| 12 | 11,007 | 0 | 97.0% | 1.3% | mixed |
| 13 | 17 | 0 | 100.0% | 91.7% | full-screen |
| 14 | 460 | 15 | 44.6% | 95.2% | mixed |

**Viewer ids: pass on documentation, not verified on data.** The dataset's own figure states that the three versions use the same user and video indices ([three-version.png](https://github.com/chongminggao/KuaiRand/blob/main/figs/three-version.png), read 22 December 2026). The 1K viewers carry ids 0 to 999. One check on data supports shared video indices: joined by id, the captions file (indexed for 27K) and the 1K video features give the same duration for 100.00% of 3,486,041 videos. Whether user ids 0 to 999 in 27K are these same viewers was not checked, because 27K is not opened in the development run.

## Embedding model

Both candidates embedded the 7,388 pool videos. The probe is a logistic regression from the caption vector to staying, with no history, scored on held-out viewers (5 folds split by viewer, 42,631 rows). The choice never saw step, nearby exposure or recent similarity.

| Model | Held-out AUC, split by viewer (decides) | Best C | AUC, split by creator (check only) |
| --- | --- | --- | --- |
| bge-m3 (chosen) | 0.5608 | 0.1 | 0.5580 |
| e5-large | 0.5589 | 0.1 | 0.5606 |

Checkpoint: `BAAI/bge-m3` at revision `5617a9f61b028005a4858fdac845db406aefb181`. Text per video: caption, then cover text. Cut at 128 tokens (1.19% of a sample was cut). Half precision: yes. Score file SHA-256: `05755be09b00d2748939495afbfd5ef8f285f2e8b23abdfe22919b1cf4b2cc5d`.

The gap between the two models is 0.0019 AUC. Under the split by creator the order is the other way round, so the choice is close to a coin toss.

The local model cache holds more than one snapshot of the chosen model: `9a0624b` (model.safetensors); `5617a9f` (1_Pooling, config.json, modules.json, pytorch_model.bin, sentencepiece.bpe.model, special_tokens_map.json, tokenizer.json, tokenizer_config.json). Which weight file the loader used was not checked. The freeze should pin one file by hash.

The split-by-viewer AUC has the same videos on both sides, so part of it is the probe remembering videos. The split-by-creator column shows what is left for creators the probe has not seen.

## Gate 1: separation

**Pass.** Rank correlation between step and nearby exposure over the analysed rows: -0.720 (needed: at most 0.8 in absolute value).

| Score | Mean | SD | 10th percentile | 90th percentile |
| --- | --- | --- | --- | --- |
| Step | 0.371 | 0.055 | 0.304 | 0.443 |
| Nearby exposure | 0.623 | 0.072 | 0.541 | 0.710 |
| Recent similarity | 0.407 | 0.045 | 0.350 | 0.464 |

Rank correlations: step with recent similarity -0.765; nearby exposure with recent similarity 0.554.

| Score | Share of variance between videos | Share between viewers |
| --- | --- | --- |
| Step | 94.2% | 3.1% |
| Nearby exposure | 81.9% | 10.0% |
| Recent similarity | 65.8% | 4.8% |

Step is one minus the cosine to the centre of the history. When histories hold thousands of videos their centres are nearly the same for every viewer, so step mostly measures how unusual the video's caption is overall, not how far it is from this viewer. This is a description of the scores; no outcome is involved.

## Gate 2: coverage

**Pass.** The middle 80% of step is cut into 8 equal bins. Each third of nearby exposure needs at least 50 rows in every bin; the fewest found is 59.

| Third | Rows per step bin, lowest step first |
| --- | --- |
| Low | 59, 244, 607, 1,199, 1,904, 2,214, 2,232, 1,904 |
| Middle | 1,150, 1,950, 2,580, 2,686, 2,184, 1,507, 864, 472 |
| High | 2,572, 2,521, 2,057, 1,396, 877, 496, 274, 156 |

| Third of nearby exposure | Step, 10th percentile (SD) | Median | 90th percentile |
| --- | --- | --- | --- |
| Low | -0.13 | 0.79 | 2.01 |
| Middle | -0.95 | -0.17 | 0.73 |
| High | -1.59 | -0.81 | 0.20 |

The gate passes on row counts, but the low and high thirds share only 0.33 SD of step between their own 10th and 90th percentiles, and their medians are 1.60 SD apart. The two-lines test looks for its break inside each third's own middle 80%, so a peak outside that shared stretch can be found in one third at most. Gate 4 shows what that does to the H2 rule.

## Exploratory results on the development viewers

### H2: does the best step move with nearby exposure?

**Main run** (exploratory, 42,631 rows, nearby exposure = `f`)

| Third of nearby exposure | Rows | Break (SD of step) | Break inside middle 80% | Slope below | Slope above | Shape | Middle peak |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Low | 14,210 | 0.88 | yes | -0.103 (p = 0.113) | -0.061 (p = 0.159) | none | no |
| High | 14,211 | -0.90 | yes | -0.128 (p = 0.143) | -0.059 (p = 0.236) | none | no |

- Delta (break in high third minus break in low third): -1.78 SD. 95% interval -2.92 to -0.82; 90% interval -2.80 to -0.93 (1,000 resamples of viewers).
- Pooled slope of step with the controls: -0.112 log-odds per SD, 95% interval -0.133 to -0.091.
- The same slope with nearby exposure also in the model: -0.030, 95% interval -0.059 to -0.002 (viewer-clustered).
- Reading by the framework's table: **familiar wins: staying only falls as the step grows**.

> **Delta is not evidence of movement here.** Neither third has a peak, yet the two breaks differ by -1.78 SD with an interval that excludes zero. The medians of step in the two thirds differ by -1.60 SD: the breaks follow where each third's rows are. Had both thirds shown a peak, the rule would have read this as a moving step. See note 1.

- Pool half 1 (video id hashed), exploratory: familiar wins: staying only falls as the step grows; delta -1.73 SD, 95% interval -2.95 to -0.71; 21,611 rows.
- Pool half 2 (video id hashed), exploratory: familiar wins: staying only falls as the step grows; delta -1.28 SD, 95% interval -2.86 to -0.45; 21,020 rows.
- Secondary outcome (rank of watch ratio among videos of similar length), exploratory: familiar wins: staying only falls as the step grows; pooled slope -0.0126 per SD, 95% interval -0.0151 to -0.0100.

### H1: own history against another viewer's (exploratory)

- Held-out log-loss with own history 0.58047; with the partner's history 0.58196; controls alone 0.58236.
- Difference (other minus own): 0.00149, 95% interval 0.00114 to 0.00187. Rule: supported if the interval lies above zero. **Supported on the development viewers.**
- AUC 0.7240 own, 0.7220 other. 42,539 rows; 92 rows had too little partner history.

### H5: do repeats wear out? (exploratory)

- Coefficient of recent similarity, per SD, with step and nearby exposure in the model: 0.0187 log-odds, 95% interval -0.0168 to 0.0545. Rule: supported if negative with an interval that excludes zero. **Not supported on the development viewers.**
- 38,383 rows. 4,248 rows open a session and have no recent similarity.
- The second version (similarity to the previous video alone) was not run. See note 2.

### H7: do the scores add to the baseline? (exploratory)

- Baseline (controls, seen-creator flag, content-only probe): log-loss 0.56783, AUC 0.7312.
- With `s`, `f`, `r` added: log-loss 0.56702, AUC 0.7322.
- Gain in held-out log-loss: 0.00081, 95% interval 0.00041 to 0.00123. Gain in AUC: 0.0009, 95% interval 0.0004 to 0.0016. Rule: supported if the log-loss interval excludes zero. **Supported on the development viewers.** 38,383 rows.

## Gate 3: placebo

**Fail.** The caption vectors were dealt out again across videos with a fixed seed, every score was recomputed, and the same rules were run (42,631 rows). The gate needs every 95% interval to include zero.

| Effect with shuffled embeddings | Estimate | 95% interval | Includes zero |
| --- | --- | --- | --- |
| H2 slope, low third, below the break | 0.40038 | 0.15334 to 0.64741 | no |
| H2 slope, low third, above the break | -0.00277 | -0.05390 to 0.04836 | yes |
| H2 slope, high third, below the break | -0.10559 | -0.32955 to 0.11838 | yes |
| H2 slope, high third, above the break | -0.02473 | -0.10852 to 0.05907 | yes |
| H2 pooled slope of step | -0.00082 | -0.02037 to 0.02041 | yes |
| H5 coefficient of r | -0.00214 | -0.03716 to 0.03184 | yes |
| H7 gain in log-loss | -0.00013 | -0.00019 to -0.00007 | no |
| H1 difference in log-loss | -0.00001 | -0.00004 to 0.00002 | yes |

- H2 reading with shuffled embeddings: **no relation**.
- "H2 slope, low third, below the break" misses zero. One two-lines slope is not a peak (a peak needs both slopes, with opposite signs), and the placebo reading above is the one that counts for H2. Whether this slope is chance was not settled; it would take more shuffles.
- The H7 gain misses zero on the negative side: the shuffled scores made held-out prediction slightly worse, which is what three useless predictors do. It cannot produce false support for H7.
- Shuffling removes meaning but not history length: shuffled nearby exposure still has a rank correlation of 0.31 with log depth (a longer history holds closer neighbours of any vector) and -0.05 with staying. Shuffled step has 0.00 and -0.00. Log depth is a control.
- With 8 intervals at 95%, at least one misses zero by chance in roughly 34% of placebo runs even when nothing is wrong. See note 5.

## Gate 4: power at the confirmatory size

Each simulated sample draws 26,285 viewers (27,285 minus the 1,000 development viewers) from the development viewers with replacement, about 1,120,486 rows. Outcomes keep the fitted effect of the controls and of nearby exposure and gain an inverted V in step, centred on the median step. With a shift of -0.5 SD the peak sits lower for high nearby exposure than for low (the best step shrinks); with +0.5 SD it sits higher (the best step grows); with 0 it is in the same place. The framework reads either sign as support for one account, so both are tried. 100 samples per line.

| Peak slope (log-odds per SD) | Planted shift (SD) | Peak found, low third | Peak found, high third | Both | Reads as movement | Mean delta (SD) | SD of delta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.050 | -0.5 | 4% | 0% | 0% | 0% | n/a | n/a |
| 0.050 | +0.0 | 0% | 0% | 0% | 0% | n/a | n/a |
| 0.050 | +0.5 | 0% | 0% | 0% | 0% | n/a | n/a |
| 0.088 | -0.5 | 30% | 3% | 0% | 0% | n/a | n/a |
| 0.088 | +0.0 | 2% | 0% | 0% | 0% | n/a | n/a |
| 0.088 | +0.5 | 0% | 0% | 0% | 0% | n/a | n/a |
| 0.100 | -0.5 | 38% | 12% | 7% | 7% | -0.87 | 0.087 |
| 0.100 | +0.0 | 0% | 0% | 0% | 0% | n/a | n/a |
| 0.100 | +0.5 | 0% | 0% | 0% | 0% | n/a | n/a |
| 0.200 | -0.5 | 100% | 100% | 100% | 100% | -0.86 | 0.047 |
| 0.200 | +0.0 | 5% | 68% | 4% | 4% | -0.49 | 0.032 |
| 0.200 | +0.5 | 0% | 0% | 0% | 0% | n/a | n/a |
| 0.500 | -0.5 | 100% | 100% | 100% | 100% | -0.68 | 0.018 |
| 0.500 | +0.0 | 37% | 100% | 37% | 37% | -0.32 | 0.018 |
| 0.500 | +0.5 | 0% | 100% | 0% | 0% | n/a | n/a |

- **Power: fail.** At the slope seen on the development rows (0.088 log-odds per SD, itself exploratory), a planted 0.5 SD shift is found with the right sign in 0% of samples when the best step shrinks with nearby exposure and in 0% when it grows. The framework asks for 80%; this run requires it in both directions. **The confirmatory run would be labelled underpowered before it starts.**
- **False alarms: fail.** With no shift planted, the rule reads movement in up to 37% of samples (slopes where a peak was found in both thirds in at least 20% of samples: 0.500). A sound rule would do so in about 5%. The "Mean delta" column of the 0.0 lines shows the bias directly: the planted peaks are in the same place.
- Why the two directions differ: the low third of nearby exposure holds high steps and the high third low steps (Gate 2; they share 0.33 SD). A peak that sits higher for the low third lies inside both thirds' ranges. A peak that sits higher for the high third lies outside both, and the test cannot place a break there.
- In the "reads as movement" column the interval for delta is delta ± 1.96 × its SD across the simulations of that line, in place of 1,000 bootstrap resamples inside every simulation. With a planted shift, movement must also have the planted sign.
- Check with the full rule, bootstrap included (4 samples per case, 100 resamples each; too few samples for a rate, enough to see whether the shortcut is far off):

| Peak slope | Planted shift (SD) | Readings |
| --- | --- | --- |
| 0.088 | -0.5 | 2 × familiar wins, 2 × partial |
| 0.088 | +0.0 | 1 × partial, 3 × familiar wins |
| 0.088 | +0.5 | 4 × familiar wins |
| 0.500 | -0.5 | 4 × moving step supported |
| 0.500 | +0.0 | 4 × partial |
| 0.500 | +0.5 | 4 × partial |

## Rules that could not be carried out as written

Nothing below was worked around silently. Each item says what happened in this run and proposes a change to `docs/framework.md` for Aru to approve.

1. **H2 compares break points, and break points follow the data, not the peak.** The two-lines break is chosen to give the weaker line more rows. Its author writes that it "conveys no interpretable meaning on its own" and is not the point where the sign switches ([Simonsohn 2018](https://journals.sagepub.com/doi/full/10.1177/2515245918805755), excerpts read; [his blog post](https://datacolada.org/62), read in full). Step and nearby exposure are correlated here (-0.720), so the low and high thirds hold different steps and their breaks differ wherever the peak is. Measured: on the development rows the two breaks differ by -1.78 SD (95% interval -2.92 to -0.82) while the two thirds' median steps differ by -1.60 SD, and neither third has a peak; in Gate 4, with the peak planted in the same place for both thirds, delta averages -0.32 SD at slope 0.500 and the rule reads movement in up to 37% of samples; with a shift of -0.5 SD planted, delta averages -0.86 SD at slope 0.200, -0.68 SD at slope 0.500, so the break difference overstates the shift; a real 0.5 SD shift is found in these shares of samples (best step shrinks / grows): 0% / 0% at slope 0.050, 0% / 0% at slope 0.088, 7% / 0% at slope 0.100, 100% / 0% at slope 0.200, 100% / 0% at slope 0.500. The rule was run as written and its reading is above. *Proposed change:* estimate the shift in one model on all rows, two lines whose break is `c0 + d × nearby exposure`, with the interval for `d` from the bootstrap over viewers; keep the two-lines test only for whether a peak exists. The replacement should pass this same simulation, in both directions and with no shift, before the freeze. A second option is to define step so that it varies within a video across viewers (see the variance table in Gate 1), which is a change to the scores and a larger decision.
2. **"The previous video" is not in the data.** `time_ms` is a request time shared by a batch of videos (median batch 6; 96.5% of random rows share their millisecond with other videos). Order inside a batch is unknown. Recent similarity `r` was computed from the 5 most recent videos with an earlier timestamp in the same session, so videos in the row's own batch never count. The H5 version with the previous video alone was not run. *Proposed change:* define `r` as written here, and replace "the previous video" by "the videos of the previous batch" or drop that version from this test.
3. **The screen check could not use the documented `is_click` rule.** The tab with most random rows (tab 1) matches the valid-play formula in only 93.5% of rows, so no tab passed the full-screen rule. The table in Gate 0 shows a cleaner signal: untapped rows have play time almost always or almost never. *Proposed change:* call a tab full-screen when at least 90% of its untapped rows show play time and a grid when at most 5% do, and use the full-screen tabs. 20.0% of history exposures have zero play time (mostly grid covers); the framework should also say whether a cover that was shown but never played belongs in history.
4. **Gate 1's replacement needs a distance the framework does not give.** Used here: the cosine that 75% of (row, recent video) pairs fall below, set from the embeddings alone. *Proposed change:* write that rule, or another, into Gate 1.
5. **Gate 3 does not say which effects count, and fails easily as written.** This run took 8 intervals: the four two-lines slopes, the pooled slope, and the H5, H7 and H1 effects. Two things follow. A single two-lines slope is not a claim the framework makes, and the H7 rule ("the interval excludes zero") passes on a loss as well as a gain. *Proposed change:* judge the placebo on the readings (no peak, no supported H1, H5 or H7), write H7 as "the interval lies above zero", and repeat the shuffle 20 times so that chance misses can be counted. One shuffle costs about 18.5 min of scoring on this laptop.
6. **Gate 4 does not say how steep the planted peak is, or which way the shift goes.** Used here: the mean absolute two-lines slope on the development rows beside a grid of slopes, and both directions, with the gate read on the weaker one. *Proposed change:* fix the slope in the framework, for example the smallest effect worth acting on, and say that both directions must reach 80%.
7. **The H2 table has no line for a valley or for thirds that disagree in direction.** When no third has a peak, this run reads the pooled slope of step. *Proposed change:* add "valley" and "mixed" readings.
8. **The video control is thin on 1,000 viewers.** Each pool video has about 6 development rows, so "the video's stay rate among other viewers" is a mean of about 5 outcomes (191 analysed rows had no other viewer and took the overall rate). On 27K it is a mean of about 150. Development estimates carry more noise from this control than confirmatory ones will.
9. **Licence.** The Zenodo records list CC BY 4.0; the dataset's GitHub repository lists CC BY-SA 4.0. The framework says CC BY-SA 4.0. Worth one line there.
10. **Caption coverage is under the gate.** 85.8% of history videos have text; the gate asks for 90%. The rest have an empty caption and no cover text, so they are left out of every history (median history: 6,940 of 7,784 videos kept). The framework does not say what a failed data gate leads to. *Options for Aru:* accept it as a stated limit; or fill the gap from another field of the dataset, which would be a new embedding input and has to be chosen before the freeze. Nothing was changed in this run.

## Choices the framework does not specify

Used in this run; each can still be changed before the freeze.

- History: distinct videos with an earlier timestamp, standard and random logs merged. Scores use those with text; the 30-video minimum is applied to all videos shown and again to videos with text.
- Slopes in the two-lines test count as significant on a viewer-clustered two-sided p below 0.05. Delta, H1, H5 and H7 use percentile intervals from the bootstrap over viewers.
- The two-lines smoother is a natural cubic spline with 5 knots; one interrupted regression is fitted per break. "Middle 80% of the step range" is the 10th to 90th percentile of step over all analysed rows.
- H1: each viewer's partner is the other viewer nearest in total distinct videos shown (ties by seed). The partner's history is cut at the same moment and never includes the row's own video. Both models are controls + step + nearby exposure.
- H7 adds step, nearby exposure and recent similarity as plain terms. The probe score is built so that no model sees its own viewers.
- The probe's strength C comes from the grid 0.1, 1, 10 by the same held-out AUC, per model.
- Controls: leave-one-out stay rates over all random rows; where a viewer or video has no other row, the overall rate.

## What the run took

| Step | Time |
| --- | --- |
| Read and index logs | 0.1 min |
| Filter the captions file | 0.4 min |
| Embed pool videos, bge-m3 | 0.5 min |
| Embed pool videos, e5-large | 0.4 min |
| Probe for model choice | 0.1 min |
| Embed all history captions with bge-m3 | 4.7 h |
| Score rows, own history | 16.7 min |
| Score rows, partner history | 15.1 min |
| Score rows, shuffled embeddings | 18.5 min |
| Score rows, shuffled, partner history | 16.9 min |
| H2 with bootstrap | 0.3 min |
| H1 | 0.0 min |
| H5 | 0.0 min |
| H7 | 0.1 min |
| Gate 3 | 0.4 min |
| Gate 4 simulation | 5.9 min |
| Gate 4 full-rule check | 12.1 min |
| **All steps** | **6.1 h** |

Disk: 9.0 GB of downloaded data, 7.6 GB of caches (embeddings 7.1 GB), 9.1 GB of model weights. Machine: one Apple-silicon laptop, device `mps`, 6 worker processes.

## What the 27K run would cost

An estimate from the numbers above. Nothing was prepared for it.

- **Embedding.** 27,666,857 more videos, about 21.7 million distinct texts at the measured 204 texts per second: about **30 hours** on this laptop. The scout's figure for a rented RTX 4090 (about 3,000 texts per second at $0.89 an hour) would make that about 3 hours and under $5; that figure is an extrapolation and was not measured.
- **Disk.** 46 GB of data unpacked (9.9 GB to download) plus about 52 GB of vectors at 1024 half-precision numbers per text: about **98 GB**. This laptop had 107 GB free before the development run, so the confirmatory run needs an external disk or a rented machine.
- **Scoring.** 1,143,032 random rows against 23 ms per row here: about 7.4 hours per pass with 6 processes; two passes are needed (own and partner history).
- **Statistics.** The bootstrap grows with rows: H2 took 0.3 min here and would take about 8.2 min there.
- **Memory.** The loader holds all logs in memory. 322,278,385 exposures would need about 21 GB that way, more than this laptop has; the confirmatory loader has to read viewer by viewer. That is not built.

## Reproduce

```bash
.venv/bin/python -m harness.kuairand fetch   # only after the owner approves the downloads
.venv/bin/python -m harness.kuairand dev
```

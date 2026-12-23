# KuaiRand development run

The development run of the first test in [`docs/framework.md`](../framework.md), on the 1,000 viewers of KuaiRand-1K. KuaiRand-27K was not downloaded or read. This file is written by `python -m harness.kuairand dev` (`report` writes it again from the saved results); do not edit it by hand.

The rules are those of the framework as amended on 22 December 2026 (its changes 1 to 12). The first version of this report, at commit `f8f4c7a`, ran the rules as first written and is what the amendments answer.

**Every effect estimate below is exploratory.** The development viewers are where choices get made; nothing here confirms or rejects a hypothesis.

Code: `adc4b4c`. Seed 0. 1,000 bootstrap resamples of viewers.

## Summary

| Gate | Number | Needed | Result | What a failure leads to |
| --- | --- | --- | --- | --- |
| 0 Data: captions | 85.8% of history videos have caption or cover text | at least 90% | **fail** | stated as a limit; videos without text are left out of histories |
| 0 Data: screen | 0.7% of random rows sit in tabs that fit neither screen | at most 5% | pass | the random rows of every tab are used, stated as a limit |
| 0 Data: viewer ids | the dataset page says all versions share user ids; not checked against 27K | identifiable | not verified | checked on the user-features file when 27K is first opened |
| 1 Separation | rank correlation of step and nearby exposure = -0.720 | at most 0.8 in absolute value | pass | one replacement for nearby exposure, then H2 is not testable |
| 2 Coverage | fewest rows in any step bin of any third = 58 | at least 50 | pass | H2 is not testable with these scores |
| 3 Placebo | most non-null readings for one rule: 1 of 20 shuffles (H1 supported) | at most 3 of 20 for each rule | pass | the confirmatory run does not start until the cause is found |
| 4 Power | a planted 0.5 SD shift is read as movement in 1% of simulated confirmatory samples when the best step shrinks with nearby exposure and 0% when it grows (peak slope 0.10 log-odds per SD) | at least 80% in both directions | **fail** | the confirmatory run is labelled underpowered before it starts, and the movement part of H2 is not testable with these scores |
| 4 Power: false alarms | 0% of samples read movement when the planted peak stays put; not a measure of the rule, because it found a peak in both thirds too rarely | at most 10% | n/a | the rule is not used; the movement part of H2 is not testable |

- Embedding model chosen: **bge-m3** (`BAAI/bge-m3`), by held-out AUC of the content-only probe.
- Rows analysed: 42,330 random exposures from 991 viewers and 7,315 videos. Stay rate 36.5%.
- H2 (exploratory): familiar wins: staying only falls as the step grows. No middle peak in either third. Pooled slope of step -0.112 log-odds per SD, and -0.030 with nearby exposure in the model. The rule for whether the best step moves did not pass Gate 4, so that part of H2 is not testable with these scores.
- H1 (exploratory): own history beats another viewer's history (held-out log-loss difference 0.00153, 95% interval 0.00117 to 0.00189).
- H5 (exploratory): recent similarity coefficient 0.019, not a supported wear-out effect.
- H7 (exploratory): the scores add held-out prediction over the baseline (log-loss gain 0.00082, AUC gain 0.0009).

**Gates that failed: 0 Data: captions, 4 Power.** What follows from each, by the framework: 0 Data: captions: stated as a limit; videos without text are left out of histories; 4 Power: the confirmatory run is labelled underpowered before it starts, and the movement part of H2 is not testable with these scores.

One thing to know before reading any effect: 94% of the variance of step lies between videos and 3% between viewers. With histories this long, step is close to a property of the video. See Gate 1.

## Data and drops

- Log rows read: 11,654,852 exposures, 1,000 viewers, 4,371,868 distinct videos.
- Random-exposure rows on every screen: 43,027.
- Left out because their tab is not a full-screen feed: **303**. Random rows on the screens used: 42,724.
- Dropped because the viewer had already been shown the video: **29**.
- Dropped because the history held fewer than 30 videos: **9**.
- Dropped because the row's own video has no caption and no cover text: **356**.
- Dropped because fewer than 30 history videos have text: **0**.
- Analysed: 42,330. Median history: 7,786 videos shown, 6,941 of them with text.

## Gate 0: data

**Captions: fail.** 85.8% of the 4,371,868 videos in the logs have caption or cover text (89.8% of exposures; 99.2% of the 7,377 random-pool videos). 100.0% have a line in the captions file at all. 18,866 lines were broken at a comma inside the caption and were repaired (see `embed_text.load_captions`). By the framework this is a stated limit: videos without text are left out of every history when scores are computed, and still count towards depth.

**Screen: pass.** A tab is full-screen when at least 90% of its untapped rows (`is_click` = 0) show play time, and a grid when at most 5% do. This rule was set after the first run, from the tab table of the development viewers; it uses play time per tab and no score. The split is clean, so the test uses the random rows of the full-screen tabs: 1, 2, 4, 5, 6, 13, 14.

| Tab | Exposures | Random rows | Untapped rows with play time | Reads as | `is_click` equals the page's valid-play rule |
| --- | --- | --- | --- | --- | --- |
| 0 | 2,404,831 | 0 | 0.0% | grid | 84.9% |
| 1 | 7,760,232 | 42,636 | 98.4% | full-screen | 93.5% |
| 2 | 402,366 | 73 | 98.8% | full-screen | 92.2% |
| 3 | 37,381 | 0 | 0.1% | grid | 93.4% |
| 4 | 895,385 | 0 | 92.1% | full-screen | 97.2% |
| 5 | 8,389 | 0 | 99.9% | full-screen | 97.6% |
| 6 | 92,786 | 0 | 99.9% | full-screen | 97.1% |
| 7 | 3,833 | 0 | 34.3% | mixed | 84.7% |
| 8 | 17,430 | 0 | 0.0% | grid | 98.7% |
| 9 | 1,911 | 0 | 0.0% | grid | 47.5% |
| 10 | 952 | 0 | 0.0% | grid | 78.2% |
| 11 | 17,872 | 303 | 9.7% | mixed | 89.6% |
| 12 | 11,007 | 0 | 1.3% | grid | 97.0% |
| 13 | 17 | 0 | 91.7% | full-screen | 100.0% |
| 14 | 460 | 15 | 95.2% | full-screen | 44.6% |

History is not restricted by screen: 20.0% of history exposures have zero play time, mostly covers in the grid, and they count as shown (framework, open decision D).

**Viewer ids: not verified on data.** The dataset's own figure states that the three versions use the same user and video indices ([three-version.png](https://github.com/chongminggao/KuaiRand/blob/main/figs/three-version.png), read 22 December 2026). The 1K viewers carry ids 0 to 999. One check on data supports shared video indices: joined by id, the captions file (indexed for 27K) and the 1K video features give the same duration for 100.00% of 3,486,041 videos. Whether user ids 0 to 999 in 27K are these same viewers is checked on the user-features file when 27K is first opened, before any log is read. 27K is not opened in the development run.

## Embedding model

Both candidates embedded the 7,377 pool videos. The probe is a logistic regression from the caption vector to staying, with no history, scored on held-out viewers (5 folds split by viewer, 42,330 rows). The choice never saw step, nearby exposure or recent similarity.

| Model | Held-out AUC, split by viewer (decides) | Best C | AUC, split by creator (check only) |
| --- | --- | --- | --- |
| bge-m3 (chosen) | 0.5631 | 0.1 | 0.5583 |
| e5-large | 0.5613 | 0.1 | 0.5605 |

Checkpoint: `BAAI/bge-m3` at revision `5617a9f61b028005a4858fdac845db406aefb181`. Text per video: caption, then cover text. Cut at 128 tokens (1.19% of a sample was cut). Half precision: yes. Score file SHA-256: `d6af877663864cfd0afae7e2917905109750291edbf9453b9d208630b4d32054`.

Weight file, pinned in the loader: `pytorch_model.bin` of revision `5617a9f`, 2,271,145,830 bytes, SHA-256 `b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38`.
The local cache also holds `model.safetensors` in snapshot `9a0624b` (SHA-256 `993b2248881724788dcab8c644a91dfd63584b6e5604ff2037cb5541e1e38e7e`). It holds exactly the same tensors as the pinned file. The embeddings in this run were made before the loader was pinned, when it could have read either file.

The gap between the two models is 0.0018 AUC. Under the split by creator the order is the other way round, so the choice is close to a coin toss.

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
| Nearby exposure | 82.0% | 10.0% |
| Recent similarity | 65.9% | 4.8% |

Step is one minus the cosine to the centre of the history. When histories hold thousands of videos their centres are nearly the same for every viewer, so step mostly measures how unusual the video's caption is overall, not how far it is from this viewer. This is a description of the scores; no outcome is involved.

## Gate 2: coverage

**Pass.** The middle 80% of step is cut into 8 equal bins. Each third of nearby exposure needs at least 50 rows in every bin; the fewest found is 58.

| Third | Rows per step bin, lowest step first |
| --- | --- |
| Low | 58, 244, 600, 1,197, 1,886, 2,197, 2,217, 1,891 |
| Middle | 1,146, 1,941, 2,569, 2,656, 2,171, 1,490, 858, 464 |
| High | 2,551, 2,504, 2,042, 1,385, 874, 493, 273, 157 |

| Third of nearby exposure | Step, 10th percentile (SD) | Median | 90th percentile |
| --- | --- | --- | --- |
| Low | -0.13 | 0.79 | 2.01 |
| Middle | -0.95 | -0.17 | 0.73 |
| High | -1.59 | -0.81 | 0.20 |

The low and high thirds share 0.33 SD of step between their own 10th and 90th percentiles, and their medians are 1.60 SD apart. The two-lines test looks for a peak inside each third's own rows, so a peak that lies outside a third's range cannot be found in that third. Gate 4 shows what that does to the H2 rule.

## Exploratory results on the development viewers

### H2: does the best step move with nearby exposure?

**Main run** (exploratory, 42,330 rows, nearby exposure = `f`)

Does a peak exist? The two-lines test in the low and the high third:

| Third of nearby exposure | Rows | Break (SD of step) | Break inside middle 80% | Slope below | Slope above | Shape | Middle peak |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Low | 14,110 | 0.89 | yes | -0.094 (p = 0.141) | -0.060 (p = 0.166) | none | no |
| High | 14,110 | -0.89 | yes | -0.117 (p = 0.183) | -0.054 (p = 0.280) | none | no |

Does it move? One model on all rows, two lines in step whose break is `c0 + d × nearby exposure`:

- `c0` = 0.17 SD of step, `d` = -0.212 SD of step per SD of nearby exposure (viewer-clustered error 0.299). Slope below the break -0.074 (p = 0.018), above it 0.014 (p = 0.603).
- Delta = `d` × 2.07 (the gap in mean nearby exposure between the high and low thirds) = **-0.44 SD of step**. 95% interval -6.15 to 6.18; 90% interval -3.39 to 0.15 (1,000 resamples of viewers). Interval from the model's own error: -1.65 to 0.77.
- The 95% interval ends at the limit of the search (`d` between -3 and 3, which is ±6.2 SD here): in at least 2.5% of resamples at each end the break's slope ran to the limit. With no peak in the rows there is nothing to pin the break down, so this interval carries no information.
- The model has no rising then falling pair of significant slopes, so its break is not the place of a peak and delta says nothing about a best step here.
- For the record, the old quantity (break of the high third minus break of the low third): -1.79 SD. It follows where each third's rows are and is no longer part of the rule.
- Pooled slope of step with the controls: -0.112 log-odds per SD, 95% interval -0.134 to -0.090.
- The same slope with nearby exposure also in the model: -0.030, 95% interval -0.059 to -0.001 (viewer-clustered).
- Reading by the framework's table: **familiar wins: staying only falls as the step grows**.

The rule for movement (both thirds have a peak, and delta's interval excludes zero) did not pass Gate 4. By the framework the movement part of H2 is not testable with these scores; delta above is shown for the record.

- Pool half 1 (video id hashed), exploratory: familiar wins: staying only falls as the step grows; delta -0.41 SD, 95% interval -6.16 to 6.22; 21,469 rows.
- Pool half 2 (video id hashed), exploratory: familiar wins: staying only falls as the step grows; delta -0.73 SD, 95% interval -6.12 to 6.18; 20,861 rows.
- Secondary outcome (rank of watch ratio among videos of similar length), exploratory: familiar wins: staying only falls as the step grows; pooled slope -0.0128 per SD, 95% interval -0.0155 to -0.0102.

### H1: own history against another viewer's (exploratory)

- Held-out log-loss with own history 0.58279; with the partner's history 0.58433; controls alone 0.58474.
- Difference (other minus own): 0.00153, 95% interval 0.00117 to 0.00189. Rule: supported if the interval lies above zero. **Supported on the development viewers.**
- AUC 0.7221 own, 0.7200 other. 42,240 rows; 90 rows had too little partner history.

### H5: do repeats wear out? (exploratory)

- Coefficient of recent similarity, per SD, with step and nearby exposure in the model: 0.0188 log-odds, 95% interval -0.0158 to 0.0548. Rule: supported if negative with an interval that excludes zero. **Not supported on the development viewers.**
- 38,096 rows. 4,234 rows open a session and have no recent similarity.
- Recent similarity uses the 5 most recent videos with an earlier request time in the same session: 96.5% of random rows share their request time with other videos (median batch 6), and the order inside a batch is not recorded. The version with the previous video alone is not run on this dataset.

### H7: do the scores add to the baseline? (exploratory)

- Baseline (controls, seen-creator flag, content-only probe): log-loss 0.57019, AUC 0.7296.
- With `s`, `f`, `r` added: log-loss 0.56938, AUC 0.7305.
- Gain in held-out log-loss: 0.00082, 95% interval 0.00043 to 0.00121. Gain in AUC: 0.0009, 95% interval 0.0004 to 0.0016. Rule: supported if the log-loss interval lies above zero. **Supported on the development viewers.** 38,096 rows.

## Gate 3: placebo

**Pass.** The caption vectors were dealt out again across videos 20 times, each with its own fixed seed. Every score was recomputed and the four rules were run on each shuffle. The gate is judged on readings: each rule may come out non-null in at most 3 of the 20 shuffles.

| Rule | Non-null readings | Allowed | Result |
| --- | --- | --- | --- |
| H2 reading other than no relation | 0 of 20 | 3 | pass |
| H1 supported | 1 of 20 | 3 | pass |
| H5 supported | 1 of 20 | 3 | pass |
| H7 supported | 0 of 20 | 3 | pass |

| Shuffle | H2 reading | H2 pooled slope of step | H1 difference in log-loss | H5 coefficient of `r` | H7 gain in log-loss |
| --- | --- | --- | --- | --- | --- |
| 1 | no relation | -0.0006 (-0.0220 to 0.0207) | 0.00001 (-0.00001 to 0.00004) | -0.0014 (-0.0358 to 0.0342) | -0.00006 (-0.00010 to -0.00002) |
| 2 | no relation | 0.0021 (-0.0163 to 0.0246) | -0.00001 (-0.00004 to 0.00001) | -0.0546 (-0.0883 to -0.0190) **(supported)** | -0.00004 (-0.00021 to 0.00012) |
| 3 | no relation | 0.0039 (-0.0166 to 0.0243) | -0.00004 (-0.00009 to 0.00000) | -0.0069 (-0.0422 to 0.0290) | -0.00017 (-0.00024 to -0.00009) |
| 4 | no relation | -0.0011 (-0.0239 to 0.0207) | 0.00000 (-0.00001 to 0.00002) | 0.0061 (-0.0332 to 0.0421) | -0.00006 (-0.00009 to -0.00002) |
| 5 | no relation | 0.0200 (-0.0006 to 0.0393) | 0.00001 (-0.00002 to 0.00005) | -0.0045 (-0.0447 to 0.0377) | 0.00001 (-0.00008 to 0.00010) |
| 6 | no relation | -0.0108 (-0.0328 to 0.0120) | 0.00002 (0.00000 to 0.00004) **(supported)** | -0.0024 (-0.0410 to 0.0407) | -0.00001 (-0.00008 to 0.00005) |
| 7 | no relation | 0.0058 (-0.0152 to 0.0265) | -0.00000 (-0.00003 to 0.00003) | 0.0326 (-0.0005 to 0.0687) | 0.00002 (-0.00009 to 0.00015) |
| 8 | no relation | 0.0074 (-0.0112 to 0.0273) | 0.00000 (-0.00004 to 0.00004) | 0.0086 (-0.0287 to 0.0439) | -0.00006 (-0.00010 to -0.00001) |
| 9 | no relation | 0.0074 (-0.0142 to 0.0268) | -0.00000 (-0.00005 to 0.00005) | 0.0148 (-0.0202 to 0.0519) | -0.00001 (-0.00011 to 0.00010) |
| 10 | no relation | -0.0090 (-0.0307 to 0.0119) | 0.00002 (-0.00002 to 0.00005) | -0.0108 (-0.0503 to 0.0287) | -0.00002 (-0.00012 to 0.00008) |
| 11 | no relation | -0.0011 (-0.0226 to 0.0194) | -0.00000 (-0.00004 to 0.00004) | -0.0235 (-0.0646 to 0.0142) | -0.00003 (-0.00017 to 0.00011) |
| 12 | no relation | -0.0077 (-0.0297 to 0.0146) | -0.00000 (-0.00002 to 0.00002) | 0.0015 (-0.0366 to 0.0423) | -0.00003 (-0.00013 to 0.00006) |
| 13 | no relation | 0.0048 (-0.0178 to 0.0275) | 0.00001 (-0.00002 to 0.00003) | -0.0140 (-0.0514 to 0.0248) | -0.00009 (-0.00015 to -0.00003) |
| 14 | no relation | -0.0054 (-0.0266 to 0.0154) | 0.00001 (-0.00001 to 0.00004) | -0.0115 (-0.0500 to 0.0265) | -0.00012 (-0.00020 to -0.00004) |
| 15 | no relation | 0.0003 (-0.0222 to 0.0233) | -0.00001 (-0.00003 to 0.00002) | -0.0037 (-0.0400 to 0.0314) | -0.00016 (-0.00023 to -0.00009) |
| 16 | no relation | -0.0018 (-0.0240 to 0.0192) | 0.00000 (-0.00005 to 0.00005) | -0.0091 (-0.0477 to 0.0254) | -0.00007 (-0.00013 to -0.00002) |
| 17 | no relation | 0.0145 (-0.0076 to 0.0374) | 0.00001 (-0.00002 to 0.00003) | 0.0071 (-0.0322 to 0.0481) | 0.00002 (-0.00009 to 0.00013) |
| 18 | no relation | 0.0090 (-0.0113 to 0.0302) | -0.00000 (-0.00003 to 0.00002) | 0.0093 (-0.0296 to 0.0478) | -0.00005 (-0.00012 to 0.00003) |
| 19 | no relation | -0.0023 (-0.0215 to 0.0177) | -0.00003 (-0.00007 to 0.00002) | 0.0167 (-0.0221 to 0.0539) | -0.00012 (-0.00019 to -0.00005) |
| 20 | no relation | -0.0006 (-0.0232 to 0.0215) | 0.00001 (-0.00002 to 0.00003) | -0.0031 (-0.0394 to 0.0354) | -0.00014 (-0.00020 to -0.00009) |

- Brackets hold 95% intervals from the bootstrap over viewers. A rule wrong 5% of the time by chance exceeds 3 of 20 in at most 2% of gates.
- In 10 of 20 shuffles the H7 interval lies below zero: the shuffled scores made held-out prediction slightly worse, which is what useless predictors do. A loss is not support for H7.
- Shuffling removes meaning but not history length: in the first shuffle, nearby exposure still has a rank correlation of 0.31 with log depth (a longer history holds closer neighbours of any vector) and -0.05 with staying. Shuffled step has 0.00 and -0.00. Log depth is a control.

## Gate 4: power at the confirmatory size

Each simulated sample draws 26,285 viewers (27,285 minus the 1,000 development viewers) from the development viewers with replacement, about 1,122,942 rows. Outcomes keep the fitted effect of the controls and of nearby exposure and gain an inverted V in step. Its break is a line in nearby exposure through the median step: with a shift of -0.5 SD the break sits that much lower in the high third than in the low third on average (the best step shrinks); with +0.5 SD it sits higher (the best step grows); with 0 it is in the same place. 100 samples per line. The gate is read at a slope of 0.10 log-odds per SD, the framework's number.

The rule reads movement when both thirds have a peak and the interval for delta excludes zero. The table gives the two parts and the rule.

| Peak slope | Planted shift (SD) | Peak found, low third | Peak found, high third | Both | Delta's interval excludes zero | **Rule reads movement** | Mean delta (SD) | SD of delta | Mean model error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05 | -0.5 | 3% | 0% | 0% | 100% | **0%** | -0.50 | 0.116 | 0.102 |
| 0.05 | +0.0 | 0% | 0% | 0% | 7% | **0%** | 0.01 | 0.125 | 0.116 |
| 0.05 | +0.5 | 0% | 0% | 0% | 97% | **0%** | 0.49 | 0.170 | 0.140 |
| 0.10 | -0.5 | 33% | 13% | 1% | 100% | **1%** | -0.49 | 0.056 | 0.051 |
| 0.10 | +0.0 | 4% | 0% | 0% | 4% | **0%** | 0.01 | 0.055 | 0.057 |
| 0.10 | +0.5 | 0% | 0% | 0% | 100% | **0%** | 0.51 | 0.087 | 0.070 |
| 0.20 | -0.5 | 100% | 100% | 100% | 100% | **100%** | -0.50 | 0.026 | 0.025 |
| 0.20 | +0.0 | 1% | 78% | 1% | 4% | **0%** | -0.00 | 0.030 | 0.029 |
| 0.20 | +0.5 | 0% | 0% | 0% | 100% | **0%** | 0.50 | 0.036 | 0.035 |
| 0.50 | -0.5 | 100% | 100% | 100% | 100% | **100%** | -0.50 | 0.010 | 0.010 |
| 0.50 | +0.0 | 34% | 100% | 34% | 3% | **1%** | 0.00 | 0.011 | 0.011 |
| 0.50 | +0.5 | 0% | 100% | 0% | 100% | **0%** | 0.50 | 0.012 | 0.014 |

- **Power: fail.** At a slope of 0.10, a planted 0.5 SD shift is read as movement with the right sign in 1% of samples when the best step shrinks with nearby exposure and in 0% when it grows. The framework asks for 80% in both directions. **The confirmatory run is labelled underpowered before it starts.** The framework also says the one-model step replaces the old comparison only if it passes this gate. It has not passed, so **the movement part of H2 is not testable with these scores as the rule stands.** Whether a peak exists is still reported, and H1, H5 and H7 go ahead.
- **False alarms: not measurable.** With no shift planted, the rule reads movement in 0% of samples at a slope of 0.10 (highest at any slope: 1%). The rule found a peak in both thirds in under 20% of those samples, so it had little chance to read movement. That is not evidence that the rule is sound.
- **The two parts, read apart.** Delta's interval alone excludes zero with the right sign in 100% of samples (shrinks) and 100% (grows) at a slope of 0.10, and in 4% when nothing moves (highest at any slope: 7%; a sound interval gives about 5%). "Mean delta" should be -0.5, 0 and +0.5 on the three kinds of line.
- Why a peak is hard to find in both thirds: the low third of nearby exposure holds high steps and the high third low steps (Gate 2; they share 0.33 SD). When the best step grows with nearby exposure, each third's peak lies towards the edge of its own rows or beyond it.
- In this table the interval for delta is delta ± 1.96 × the model's own viewer-clustered error, in place of 1,000 bootstrap resamples inside every simulation. "SD of delta" beside "Mean model error" shows how close that error is to the spread actually seen. With a planted shift, movement must also have the planted sign.
- Check with the full rule, bootstrap included (4 samples per case, 100 resamples each; too few samples for a rate, enough to see whether the shortcut is far off):

| Peak slope | Planted shift (SD) | Readings |
| --- | --- | --- |
| 0.10 | -0.5 | 3 × mixed, 1 × partial |
| 0.10 | +0.0 | 4 × mixed |
| 0.10 | +0.5 | 4 × mixed |
| 0.50 | -0.5 | 4 × moving step supported |
| 0.50 | +0.0 | 3 × partial, 1 × fixed sweet spot fits better |
| 0.50 | +0.5 | 4 × partial |

## Open points

Each of these is for Aru. A point that has been decided says so; the others are open.

1. **The H2 rule is short of power at the framework's slope, and the part that falls short is finding the peak.** At a slope of 0.10 the two-lines test finds a peak in both thirds in 1% of samples (shrinks) and 0% (grows), while delta's interval excludes zero in 100% and 100%. For comparison, the one model itself shows a rising then falling slope, each significant, in 100% and 100% of those samples, and in 100% when the planted peak stays put (a peak is planted there too, so that is a correct finding). *One option, not applied and not tested for false peaks:* read the existence of a peak from the one model as well. Before that could be a rule it would need its own check that a curve which only flattens is not called a peak, and a new pass through this gate. The other option is to keep the rule and report the movement part of H2 as not testable. **Decided by Aru on 23 December 2026: the rule is kept.** The movement part of H2 is reported as not testable with these scores, and the first option is not pursued.
2. **Step barely varies between viewers** (3.1% of its variance; framework, open decision A). H1 and the moving step are claims about the viewer, and this score mostly describes the video.
3. **The video control is thin on 1,000 viewers.** Each pool video has about 6 development rows, so "the video's stay rate among other viewers" is a mean of about 5 outcomes (182 analysed rows had no other viewer and took the overall rate). On 27K it is a mean of about 150. Development estimates carry more noise from this control than confirmatory ones will.
4. **Caption coverage is a stated limit** (85.8%; framework, open decision B). The median history keeps 6,941 of 7,786 videos.
5. **Viewer ids are not verified on data.** See Gate 0.

## How this run differs from the first

- **Scores.** Step and nearby exposure are computed by `taste.prefix_scores`, the same formulas arranged to normalise a viewer's history once. On the rows of the first run the two versions agree to within 3 × 10⁻¹⁵ (checked by hand, 22 December 2026), so the score file's hash differs from the first report's and the scores do not.
- **Rows.** The screen rule leaves out the random rows of tabs that are not full-screen. Caches are kept per set of rows.
- **H2.** Delta comes from one model on all rows. The simulation plants the shift as a line in nearby exposure; the first run planted it as a step between thirds.
- **Placebo.** Twenty shuffles judged on readings, where the first run had one shuffle judged on eight intervals.
- **Gate 4.** Read at a fixed slope of 0.10, where the first run used the slope seen on the development rows.

## Shortcuts in the code

The choices the framework fixes are listed there under "Choices fixed on the development run". These belong to the code:

- The one model for delta is fitted by maximum likelihood: a grid of starting points, then damped Gauss-Newton steps on the break while the other coefficients are refitted. It is a segmented regression with the break written as a line in nearby exposure, and is this project's own construction.
- Bootstrap resamples refit that model from the full-sample estimate, without the grid.
- When not both thirds have a peak, delta is not bootstrapped in the placebo runs and the full-rule check, because no reading depends on it.

## What the run took

| Step | Time |
| --- | --- |
| Read and index logs | 0.1 min |
| Filter the captions file | 0.4 min |
| Embed pool videos, bge-m3 | 0.4 min |
| Embed pool videos, e5-large | 0.4 min |
| Probe for model choice | 0.1 min |
| Embed all history captions with bge-m3 (done in the first run, reused) | 4.7 h |
| Score rows, own history | 0.6 min |
| Score rows, partner history | 0.5 min |
| Score rows for 20 placebo shuffles, own and partner history | 1.3 h |
| Probes for the placebo shuffles | 0.6 min |
| The four rules on the placebo shuffles | 4.8 min |
| H2 with bootstrap | 1.3 min |
| H1 | 0.0 min |
| H5 | 0.0 min |
| H7 | 0.1 min |
| Gate 4 simulation | 40.0 min |
| Gate 4 full-rule check | 11.7 min |
| **All steps** | **7.0 h** |

Disk: 9.0 GB of downloaded data, 7.9 GB of caches (embeddings 7.1 GB), 9.1 GB of model weights. Machine: one Apple-silicon laptop, device `mps`, 6 worker processes.

## What the 27K run would cost

An estimate from the numbers above. Nothing was prepared for it.

- **Embedding.** 27,666,857 more videos, about 21.7 million distinct texts at the measured 204 texts per second: about **30 hours** on this laptop. The scout's figure for a rented RTX 4090 (about 3,000 texts per second at $0.89 an hour) would make that about 3 hours and under $5; that figure is an extrapolation and was not measured.
- **Disk.** 46 GB of data unpacked (9.9 GB to download) plus about 52 GB of vectors at 1024 half-precision numbers per text: about **98 GB**. This laptop had 107 GB free before the development run, so the confirmatory run needs an external disk or a rented machine.
- **Scoring.** 1,143,032 random rows against 0.8 ms per row here: about 15.1 min per pass with 6 processes, if histories are as long as here; two passes are needed (own and partner history). The embedding matrix would no longer fit in memory, which this figure does not allow for.
- **Statistics.** The bootstrap grows with rows: H2 took 1.3 min here and would take about 35.7 min there.
- **Memory.** The loader holds all logs in memory. 322,278,385 exposures would need about 21 GB that way, more than this laptop has; the confirmatory loader has to read viewer by viewer. That is not built.

## Reproduce

```bash
.venv/bin/python -m harness.kuairand fetch   # only after the owner approves the downloads
.venv/bin/python -m harness.kuairand dev --check-sims 4
```

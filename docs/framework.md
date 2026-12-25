# The moving step: framework and tests

22 December 2026. This page states the hypothesis, defines every quantity in it, and says what result would count against each claim. The development run of the first test is done: [`results/kuairand-dev.md`](results/kuairand-dev.md). The confirmatory run has not started, and no hypothesis has been confirmed or rejected.

**Amended after the development run.** The development run found rules on this page that cannot be carried out as written. The changes are written in place and marked "(change N)". ["Changes after the development run"](#changes-after-the-development-run) lists each one with the rule it replaced and the reason. They are this project's proposals, and the owner approved all 12 on 22 December 2026.

The evidence for and against is in [`evidence.md`](evidence.md). That page also says, for each paper, whether the full text or only the abstract was read.

## The claim

> Taste is accumulated exposure: what grabs a viewer is a small step away from what they have seen, and the right size of step changes with how much they have seen.

Three parts can each fail on their own:

1. **It is relative to the viewer.** The same video is a small step for one viewer and a large step for another.
2. **There is a best step.** Staying is highest at a middle distance. It is lower for videos that are too close and for videos that are too far.
3. **The best step moves.** Its place depends on how much the viewer has already seen around that video.

Until December 2026 this repo claimed a fixed sweet spot: one band of preferred novelty per audience, set from percentiles. That is now the rival claim (part 2 without part 3). The first test is built to tell the two apart.

## Why this version

**For it**

- **No formal model has a fixed band.** In every published model where liking is learned from exposure, the best point moves as the observer's state changes. The best-known one is [Brielmann & Dayan 2022](https://doi.org/10.1037/rev0000337): value is a fluency term plus a learning term, and an inverted U appears only when both are active.
- **A fixed inverted U is not what the studies show.** Across 20 studies that measured typicality by machine and related it to success, the shape splits four ways. The closest match to this repo's novelty score, [Yu et al. 2023](https://arxiv.org/abs/2207.12943) on 51,411 songs, found a straight downward line, and a quadratic fitted no better. A group-level inverted U can also be an average of people whose liking only falls and people whose liking only rises ([Güçlütürk et al. 2016](https://doi.org/10.3389/fnhum.2016.00112)).
- **Nobody has run the test.** No paper found relates watching to embedding distance from a viewer's own history on randomly shown short video.

**Against it**

- **The one direct lab test of a moving best point was null.** Seven hearings of a melody lowered liking but left the preferred level of surprise where it was (interaction p = 0.38; [Gold et al. 2019](https://doi.org/10.1523/JNEUROSCI.0428-19.2019)).
- **The field evidence does not test the curve.** [Li & Tuzhilin 2026](https://arxiv.org/abs/2611.14938) (preprint) built a ranker on a moving peak and raised click-through by 2.75 points in a randomised test on 516,201 users. That shows the ranker works. It does not show the shape of the curve. The shape comes from their survey, and the two sets of notes behind `evidence.md` disagree on its sample size.

**The direction is disputed**, which is why either sign is a result:

- *The step shrinks with exposure.* You need knowledge around a thing before a gap in it can pull you. Li & Tuzhilin put the peak at `reference gap × (1 − context)`. In their survey the peak sat at a smaller gap when context was high.
- *The step grows with exposure.* The more of something an audience has seen, the more a departure from it pays. Two studies point this way, both read at abstract level only: atypical TikTok dance videos gain more likes the more of the trend viewers have seen ([Bravin et al. 2026](https://doi.org/10.1177/00222429261466668)), and in console games conformity pays early in a category and moderate difference pays later ([Zhao et al. 2018](https://ideas.repec.org/a/inm/ororsc/v29y2018i4p588-611.html)). Reading these audience-level results as a claim about one viewer's history is this project's interpretation, not the authors'.

## Definitions

A viewer `v` is shown a video `x` at time `t`.

| Name | Symbol | Definition | In code |
| --- | --- | --- | --- |
| History | `H` | The videos `v` was shown before `t` | `harness/kuairand/loader.py` |
| Embedding | `e(x)` | A unit vector for `x` from one frozen model | `harness/embed.py` (images), `harness/kuairand/embed_text.py` (captions) |
| Step | `s` | 1 − cosine between `e(x)` and the mean embedding of `H` | `taste.novelty(x, H)` |
| Nearby exposure | `f` | Mean cosine of `x` to its 5 nearest videos in `H` | `taste.familiarity(x, H)` |
| Depth | `n` | The number of videos in `H` | `harness/kuairand/loader.py` |
| Recent similarity | `r` | Mean cosine of `x` to the 5 most recent videos with an earlier request time in the same session (change 2) | `taste.recent_similarity(x, S)` |
| Stay | `y` | 1 if `v` watched `x` for at least 3 seconds, else 0 | `harness/kuairand/loader.py` |

Notes on these choices:

- **"How much they have seen" is nearby exposure `f`.** That is the primary reading. Depth `n` is a control and a secondary reading.
- **`k` = 5, the last 5 videos and the 3-second threshold are this project's choices.** The 3 seconds matches `stay3` in the human study. None of the three comes from a paper.
- **Step and nearby exposure are close relatives.** Both measure how dense the history is around the video. They come apart only when a history has several clusters: a video can be far from the centre and still sit inside one cluster. Li & Tuzhilin make the same point about centroid-only scores. If the two are too correlated in the data, part 3 cannot be tested with them (see Gate 1).
- **The embedding is a weak stand-in for what a person finds typical.** Centroid cosine tracked human typicality ratings at ρ = 0.015 to 0.146 for standard vision models and 0.265 for CLIP image embeddings ([Vemuri et al. 2024](https://arxiv.org/abs/2405.16128), preprint). No study compares embedding distance with human familiarity ratings for video.
- **On long histories, step is close to a property of the video.** On the development viewers 94.2% of the variance of step lay between videos and 3.1% between viewers (nearby exposure: 81.9% and 10.0%). The median history held 7,784 videos, and the centres of histories that long are nearly the same for every viewer. This was measured on the scores alone, with no outcome involved ([Gate 1 in the development report](results/kuairand-dev.md#gate-1-separation)). It limits what H1 and H2 can show with step as defined here. See open decision A.

## Hypotheses

The numbers H1 to H7 come from the earlier documents in this repo. H1, H5 and H7 keep their meaning. **H2 is redefined here.** In `evidence.md` and in `study/PROTOCOL.md`, H2 still means the fixed inverted U. H3 (hook against body) and H6 (faces against scenes) are not part of this framework.

| | Claim | Prediction | Counts against it |
| --- | --- | --- | --- |
| **H2** (headline) | The best step moves with nearby exposure | Staying peaks at a middle step, and the peak sits at a different step for low and high `f` | No middle peak, or a peak in the same place for low and high `f` |
| **H1** | Step is relative to the viewer | Scores from the viewer's own history predict staying better than scores from another viewer's history | No difference between own and other history |
| **H5** | Repeats wear out | Higher recent similarity `r` lowers staying, with `s` and `f` held fixed | A zero or positive effect of `r` |
| **H7** | The scores add something | Adding `s`, `f` and `r` improves held-out prediction over the baseline in "Baselines" | The gain's interval includes zero or lies below it |
| H4 | Returning novelty | Parked. See "Parked" | — |

## The first test: KuaiRand random rows

**Why this dataset.** [KuaiRand](https://kuairand.com/) is the only public short-video log found with randomised exposure. From 22 April to 8 May 2022, Kuaishou replaced about 0.37% of recommended videos with a uniform draw from a pool of 7,583 videos. That gives 1,186,059 random exposures across 27,285 users. The licence is CC BY-SA 4.0 on the dataset's GitHub repository and CC BY 4.0 on its Zenodo records (change 9). The counts and sizes in this section were read from the dataset's own page on 22 December 2026. The dates and the licence are as recorded in [`evidence-notes/datasets_and_baselines.md`](evidence-notes/datasets_and_baselines.md).

**Why random rows matter.** For the same users and videos, the mean watch ratio (time watched divided by video length) is 0.336 when the recommender chose the video and 0.133 when it was random ([audit preprint](https://arxiv.org/abs/2611.05006)). A test on recommender-chosen rows would mostly measure the recommender.

**What the design removes.** Each pool video is shown to about 150 random viewers. The video's stay rate among those viewers captures what all viewers share about it: quality, length, creator size. What is left is the match between this viewer and this video, which is what the claim is about.

### Which version of the data

| Version | Viewers | Random rows | Full history? | Size | Role |
| --- | --- | --- | --- | --- | --- |
| KuaiRand-1K | 1,000, sampled from 27K | 43,028 on the dataset's page; 43,027 in the files as read | Yes | 4.3 GB | Development |
| KuaiRand-27K | 27,285 | 1,186,059 | Yes | 46 GB | Confirmatory |
| KuaiRand-Pure | 27,285 | 1,186,059 | No. Logs for the 7,583 pool videos only | 194 MB | Not used. A viewer's history cannot be built from it |

The development run fits on a laptop: it took 6.1 hours, 4.7 of them embedding 3.4 million captions. The confirmatory run does not. Estimated from the development run, it needs about 98 GB of disk, about 30 hours of embedding on the same laptop for about 21.7 million more distinct captions, and a loader that reads viewer by viewer, which is not built ([cost section of the report](results/kuairand-dev.md#what-the-27k-run-would-cost)).

### Setup

- **History.** For each random row, `H` is every video the viewer was shown before it, from 8 April, when the logs start.
- **History includes covers that never played** (change 3). A video counts as shown whether or not it played. 20.0% of history exposures on the development viewers have zero play time, mostly covers in the grid. This is what the development run did. Whether such a cover belongs in history is open decision D.
- **Rows dropped.** A random row is dropped if the viewer had already been shown that video, or if `H` holds fewer than 30 videos. Both counts are reported. A row is also dropped if its own video has no caption and no cover text, or if fewer than 30 of its history videos have text, because it cannot be scored (change 10). Those counts are reported too. On the development viewers the four counts were 29, 9, 358 and 0.
- **Videos without text.** A history video with no caption and no cover text is left out of `H` when scores are computed. It still counts towards depth `n` (change 10).
- **Embedding.** KuaiRand has captions and cover text, and no video frames. The test embeds caption plus cover text with one multilingual sentence model. Two candidates, BGE-M3 and multilingual-E5-large, are compared on the development viewers. The one whose content-only probe (see "Baselines") has the higher held-out AUC is kept. That choice never looks at `s`, `f` or `r`. On the development viewers BGE-M3 was kept: AUC 0.5631 against 0.5613 on the rows the screen rule keeps (0.5608 against 0.5589 on all random rows in the first run). The order is the other way round when the probe is split by creator, so the choice is close to a coin toss.
- **Outcome.** `y` = 1 if `play_time_ms` ≥ 3,000. Secondary: the rank of the watch ratio among videos of similar length, because raw watch ratio depends on length.
- **Controls in every model.** The viewer's stay rate on their other random rows, the video's stay rate among other viewers' random rows, log video length and log depth `n`.
- **Sessions.** The log fields listed on the dataset's page include no session id. A session ends at a gap of 30 minutes or more.
- **Screen.** Kuaishou has a full-screen feed and a two-column grid, where a video plays only after a tap. Staying 3 seconds means different things on the two. The `tab` field marks the screen. Whether it separates them cleanly is checked at Gate 0, and the test uses full-screen rows only if it does. A tab is full-screen when at least 90% of its untapped rows (`is_click` = 0) show play time, and a grid when at most 5% do (change 3).
- **Recent similarity.** `time_ms` is the time of a request, and a request returns a batch of videos (median 6). The order inside a batch is not recorded. So `r` uses only videos with an earlier request time in the same session, and a video never counts videos of its own batch. A row that opens a session has no `r` and is left out of the H5 and H7 models (change 2).
- **Uncertainty.** 1,000 bootstrap resamples of viewers. Tests are two-sided at α = 0.05.

### Decision rules

**H2.**

1. Split confirmatory rows into thirds of `f`. The cut points are global, not per viewer.
2. In the low third and in the high third, run the two-lines test ([Simonsohn, read from his blog post](https://datacolada.org/62)): a logistic regression of `y` on step with a break at `c`, plus the controls. A middle peak means a positive slope below `c` and a negative slope above it, each significant, with `c` inside the middle 80% of the step range. A squared term is not used, because it can call a curve an inverted U when it only flattens. This test decides only whether a peak exists. Its break is placed to give the weaker line more rows, and it is not an estimate of where the peak is ([Simonsohn 2018](https://journals.sagepub.com/doi/full/10.1177/2515245918805755), excerpts read).
3. Estimate the movement in one model on all confirmatory rows (change 1). The model is a logistic regression of `y` on two lines in step whose break is `c0 + d × f`, plus `f` and the controls. `f` is in standard deviations, so `d` is how far the best step moves for each SD of nearby exposure. Δ = `d` × (mean `f` of the high third − mean `f` of the low third), in standard deviations of step, so Δ still compares the low and high thirds. Its intervals come from the bootstrap over viewers.

Step 3 replaces the comparison of the two thirds' break points only if it passes Gate 4. If it does not pass, the movement part of H2 is reported as not testable with these scores. Whether a peak exists is still reported, and H1, H5 and H7 go ahead.

| Result | Reading |
| --- | --- |
| Middle peak in both thirds, and the 95% interval for Δ excludes zero | Moving step supported. The sign of Δ says which account holds |
| Middle peak in both thirds, and the 90% interval for Δ lies inside ±0.25 SD | The fixed sweet spot fits better |
| Middle peak in both thirds, neither of the above | Inconclusive on whether it moves |
| Middle peak in one third only | Partial. Reported as such, and counted as support for neither claim |
| Staying only falls as the step grows | Familiar wins. There is no best step |
| Staying only rises as the step grows | Novel wins. There is no best step |
| No relation | These scores do not carry the signal, at least in caption embeddings |
| A valley in either third: a negative slope below `c` and a positive slope above it, each significant (change 7) | Valley. Counts against a best step |
| No peak or valley, and a straight line in step fitted in each third has a significant slope in both, with opposite signs (change 7) | Mixed. Reported as such, and counted as support for neither claim |

When neither third has a peak or a valley, "only falls", "only rises" and "no relation" are read from the slope of step in one model on all rows with the controls: a 95% interval below zero, above zero, or including zero. The slope with `f` also in the model is reported beside it (change 7).

**H1.** Score every row a second time against the history of another viewer: the one nearest in depth `n`, never the same viewer, drawn with a fixed seed. Fit both versions with 5 folds split by viewer. H1 is supported if the 95% interval for the difference in held-out log-loss excludes zero in favour of own history.

**H5.** Add `r` to the H2 model. H5 is supported if its coefficient is negative and the 95% interval excludes zero. The version with similarity to the previous video alone, which the human study registers, is not run on this dataset: the previous video cannot be identified (change 2).

**H7.** Add `s`, `f` and `r` to the baseline. H7 is supported if the 95% interval for the gain in held-out log-loss lies above zero (change 5). The gain in AUC is reported beside it.

The ±0.25 SD margin, the 30-video minimum and the 30-minute gap are this project's choices. They can be changed on the development viewers and not after the freeze.

### Choices fixed on the development run

The rules above left these open. The development run made each choice below, and the confirmatory run uses the same ones (change 11).

- **History.** Distinct videos with an earlier request time, with the standard and random logs merged.
- **Text.** Caption, then cover text, cut at 128 tokens (1.19% of a sample was cut). Half precision.
- **Significance of a two-lines slope.** A two-sided p below 0.05 with errors clustered by viewer. Δ, H1, H5 and H7 use percentile intervals from the bootstrap over viewers.
- **Two-lines details.** The smoother is a natural cubic spline with 5 knots. "The middle 80% of the step range" is the 10th to 90th percentile of step over all analysed rows.
- **H1 partner.** The other viewer nearest in total distinct videos shown, with ties broken by the seed. The partner's history is cut at the same moment and never includes the row's own video. Both models are the controls plus `s` and `f`.
- **H7 model.** `s`, `f` and `r` enter as plain terms. The probe score is built so that no model sees its own viewers. The probe's strength C comes from the grid 0.1, 1, 10 by held-out AUC.
- **Controls.** Stay rates leave the row itself out. A viewer or video with no other random row takes the overall rate.
- **Similar length.** For the secondary outcome, videos of similar length are those in the same tenth of duration.

### Gates before the confirmatory run

All are checked on the development viewers only. Each gate says what a failure leads to (change 8).

0. **Data.**
   - *Captions.* At least 90% of history videos have a caption or cover text. If fewer do, the share is reported as a limit, and videos without text are left out of histories as described under "Setup" (change 10). On the development viewers the share was 85.8%, so this limit applies. Filling the gap from another field is open decision B.
   - *Screen.* The `tab` field separates the full-screen feed from the grid, by the rule under "Setup". The split is clean if at most 5% of random rows sit in tabs that fit neither screen. If it is not clean, the test uses the random rows of every tab and reports that as a limit (change 3).
   - *Viewer ids.* The 1,000 development viewers can be identified in 27K, so they can be left out of the confirmatory run. The dataset's own figure says the versions share user ids. That is checked on the user-features file when 27K is first opened, before any log is read (change 12). If they cannot be identified, they stay in and that is reported as a limit.
1. **Separation.** The rank correlation between `s` and `f` must be 0.8 or lower in absolute value. If it is higher, `f` is replaced once by the share of the 10 most recent history videos that lie within a fixed distance of `x`, which is the version Li & Tuzhilin ran in production. The fixed distance is the cosine that 75% of all pairs of a row and one of its 10 recent videos fall below, set from the embeddings alone (change 4). If that also fails, H2 is reported as not testable with these scores, and H1, H5 and H7 go ahead.
2. **Coverage.** Each third of `f` must hold rows across the middle 80% of the step range: with that range cut into 8 equal bins, every bin of every third holds at least 50 rows (change 6). The stretch of step that the low and high thirds share between their own 10th and 90th percentiles is reported beside it. If the gate fails, H2 is reported as not testable with these scores, and H1, H5 and H7 go ahead.
3. **Placebo.** The embeddings are shuffled across videos 20 times with fixed seeds, and each rule is run on each shuffle. The gate is judged on the readings, not on single coefficients (change 5). It passes if each of these happens in at most 3 of the 20 shuffles: an H2 reading other than "no relation", H1 supported, H5 supported, H7 supported. A rule that is wrong 5% of the time by chance exceeds 3 of 20 in 1.6% of gates. If the gate fails, the confirmatory run does not start until the cause is found on the development viewers and the gate passes.
4. **Power.** Simulated outcomes are built from the development rows with a peak in step whose slopes are 0.10 log-odds per SD on each side (change 6). At a stay rate of 36% that is about 2.3 percentage points per SD. The peak is planted three ways: 0.5 SD lower for high `f` than for low, 0.5 SD higher, and in the same place. The H2 rule is run on each at the confirmatory sample size.
   - If the rule finds the planted shift, with the right sign, in under 80% of samples in either direction, the confirmatory run is labelled underpowered before it starts.
   - If the rule reads movement in more than 10% of the samples with no shift, it is not used, and the movement part of H2 is reported as not testable with these scores.

### Rules for the run

1. **Split by viewer.** The 1,000 viewers in KuaiRand-1K are the development set. Every choice is made there. The other viewers in 27K are used once.
2. **The same 7,583 videos are on both sides.** The result therefore speaks to new viewers of these videos, not to new videos. As a check, the pool is split in half by hashing the video id, and the H2 reading is reported for each half.
3. **Freeze before joining.** The code commit, the model checkpoint (its revision and the SHA-256 of the weight file that is loaded; change 12), the history rule and the score file are fixed, and the score file's hash is posted, before any score is joined to `play_time_ms` for the confirmatory viewers.
4. **Report it either way.** The H2 table is the full list of readings. A null result gets the same write-up as a positive one.

### Baselines

H7 compares against a model that already has:

- the controls listed under "Setup"
- whether the viewer has seen this creator before. This id-based flag alone raised ranking quality by 5.5% on KuaiRec in a [2026 preprint](https://arxiv.org/abs/2612.07549)
- a content-only probe: a logistic regression from the caption embedding to `y`, with no history

The probe matters most. If the scores add nothing over a probe on the same embedding, the embedding knows the answer and the exposure story adds nothing.

### What this test cannot show

- **Exposure against interest.** A viewer's history was chosen by a recommender to fit their interests. "Like their history" and "interesting to them" cannot be separated here. H1 can show taste is relative to the viewer. It cannot show that exposure caused it. Only an experiment that changes what people are shown can, and lab studies that did so found small effects on liking.
- **Looks and sound.** Captions are not pictures. A result on caption embeddings is a result about topic and wording.
- **Position.** KuaiRand does not release where in the list the random video sat.
- **One platform, 17 days, 2022.**

### Changes after the development run

**Approved by the owner on 22 December 2026.** Every change below is this project's proposal. Each was written after the development run, on the 1,000 development viewers only. No confirmatory row has been read. The numbers come from [`results/kuairand-dev.md`](results/kuairand-dev.md), and every effect estimate there is exploratory.

| | Before | Now | Why |
| --- | --- | --- | --- |
| 1 | H2 compared the break points of the two-lines test in the low and high thirds | One model on all rows estimates the movement `d`. The two-lines test only decides whether a peak exists. The new rule must pass Gate 4 first | The break follows where the rows are, not where the peak is. With no peak in either third, the breaks still differed by 1.78 SD. In simulation the old rule read movement in 37% of samples with no shift, and found a real shift 100% of the time in one direction and 0% in the other |
| 2 | `r` used "the last 5 videos". H5 was also run on the previous video alone | `r` uses videos with an earlier request time. The previous-video version is not run here | 96.5% of random rows share their request time with other videos, so the previous video cannot be identified |
| 3 | The screen check had no stated rule. History did not say whether unplayed covers count | A tab is full-screen when at least 90% of its untapped rows show play time, a grid when at most 5% do. Unplayed covers count as shown | The rule fixed before the data was opened, based on `is_click`, found no full-screen tab. Under the new rule 0.7% of development random rows (303, in tab 11) fit neither screen and are left out |
| 4 | Gate 1's replacement used "a fixed distance" with no value | The cosine that 75% of row and recent-video pairs fall below | The rule needed a number. Gate 1 passed (−0.720), so the replacement was not used |
| 5 | Gate 3 needed every interval to include zero, on one shuffle. H7 was supported if its interval excluded zero | Gate 3 is judged on readings across 20 shuffles. H7 needs an interval above zero | 2 of 8 intervals missed zero on the one shuffle, while the readings were null. One was a single two-lines slope, which is not a claim. The other was a loss in H7, which the old wording counted as support. With 8 intervals at least one misses by chance in about 34% of runs |
| 6 | Gate 2 gave no bin count. Gate 4 gave no slope for the planted peak and no direction | 8 bins of at least 50 rows. A slope of 0.10, both directions at 80%, and at most 10% false alarms | The run had to pick these. The gate was read on the weaker direction |
| 7 | The H2 table had no reading for a valley, or for thirds that point opposite ways | "Valley" and "Mixed" added. The rule for "only falls" and "only rises" is written down | The run read the pooled slope of step when no third had a peak, and the table did not say so |
| 8 | Only Gate 1 and Gate 4 said what a failure leads to | Every gate says what a failure leads to | Gates 0, 3 and 4 failed on the development run, and the page did not say what follows |
| 9 | Licence given as CC BY-SA 4.0 | Both licences named | The Zenodo records say CC BY 4.0 |
| 10 | Rows and history videos without text were not mentioned | Both are left out of scoring, and the counts are reported. A caption share under 90% is a stated limit | 14.2% of history videos have no caption and no cover text. 358 random rows had no text of their own |
| 11 | Several details were not specified | "Choices fixed on the development run" lists them | They have to be frozen with the rest |
| 12 | The freeze named "the model checkpoint". Viewer ids were taken from the dataset's page | The weight file is pinned by hash. Viewer ids are checked on the user-features file of 27K | The local cache held two snapshots of the model with different weight files. Shared user ids were not checked on data |

**Built and run on 22 December 2026.** All 12 changes are in the code, and the development run was repeated with them ([report](results/kuairand-dev.md); every effect estimate there is exploratory).

- **Gate 3 passes.** Over 20 shuffles the H2 reading was "no relation" 20 times, H1 came out supported once, H5 once and H7 never. The 20 shuffles took 1.3 hours of scoring, not the 12 estimated, because the scorer now normalises a viewer's history once.
- **Gate 4 fails on power, so the movement part of H2 is not testable with these scores as the rule stands.** At a slope of 0.10 the rule read a planted 0.5 SD shift as movement in 1% of simulated samples when the best step shrinks and 0% when it grows. The part that fails is step 2: the two-lines test found a peak in both thirds in 1% and 0% of samples. Step 3 did what it was built for: Δ's interval excluded zero with the right sign in 100% of samples in both directions and in 4% when nothing moved, and the mean Δ was −0.49, 0.01 and 0.51 for planted shifts of −0.5, 0 and +0.5.
- **False alarms could not be measured for the whole rule**, because it found a peak in both thirds too rarely to read movement at all.

**Decided by the owner on 23 December 2026: the rule is kept.** The movement part of H2 is reported as not testable with these scores. Whether a peak exists is still reported, and H1, H5 and H7 go ahead. The other option, reading the existence of a peak from the one model too (this project's proposal, report open point 1), was not taken and is not tested.

**Open decisions for the owner.** The approval covers the default named in each. The other option stays open until the freeze.

- **A. Whether to redefine step.** 94.2% of the variance of step lies between videos. A step that varies within a video across viewers would need a different history rule, for example the centre of the most recent videos only. That changes the scores, so it changes every test on this page. Default: step stays as defined, and the limit is stated.
- **B. The caption gap.** Default: accept 85.8% as a stated limit. The other option is to fill the gap from another field of the dataset, which is a new embedding input and has to be chosen before the freeze.
- **C. The slope in Gate 4.** 0.10 log-odds per SD is this project's choice of the smallest peak worth finding. On the development rows the mean absolute two-lines slope was 0.088, with no peak.
- **D. Unplayed covers in history.** Default: they count as shown. The other option is a history of played videos only.
- **E. The cost of Gate 3.** 20 shuffles is this project's choice. Fewer shuffles cost less and count chance misses less well.

## The same test on pictures: SegMM

**Proposal of 25 December 2026. Not approved, and nothing has been run.** The owner asked on 25 December for the first test to be tried on pictures after the caption run came back mostly null. Everything in this section is this project's own proposal. It was written from the interaction log and the first 60,000 lines of the feature files, before any score existed. No score has been joined to an outcome.

**Every estimate from this run is descriptive.** It is not exploratory evidence for a cause and not a confirmation. The reason is the first line of the table below.

### The dataset

[SegMM](https://github.com/hezy18/SegMMInterest/blob/main/SegMM.md) is a Kuaishou log released with a SIGIR 2025 paper ([He et al.](https://arxiv.org/abs/2504.04237); abstract read, paper not read). The dataset page and the feature script were read in full on 25 December 2026.

- **Log.** 902,115 rows, 2,368 viewers, 362,430 videos, 3.35 days, videos of 5 to 200 seconds. The page gives the viewer and video counts and says "3 days"; the rest was counted from the file. Timestamps are shifted, so the dates are unknown. The page does not say how the viewers or the days were picked.
- **Pictures.** One vector per segment, where a segment is one frame taken every 5 seconds ([feature script](https://github.com/hezy18/SegMMInterest/blob/main/data_process/visual_feature_extractor.py)). The script loads `clip-vit-large-patch14-336` and averages the last layer over the image patches. That gives 1,024 numbers per frame. It is not the image embedding CLIP was trained to compare with text. The vectors come in five files of 1,003,901 lines each.
- **Licence.** None is stated on the dataset page or in the repository.
- **Not here.** No captions, no sound, no creator id, no screen or tab field, no random-exposure flag, no position in the feed.

### What is different from KuaiRand

| | KuaiRand caption run | SegMM picture run | What follows |
| --- | --- | --- | --- |
| Who chose the video | A uniform random draw for the tested rows | The recommender, for every row | Nothing here is causal. A recommender picks videos near a viewer's history that it expects them to watch, so staying and closeness to history are tied together by construction |
| Stay rate (3 s or more) | 36.5% of analysed rows | 75.3% of all rows | The outcome sits near its ceiling. The log has no row with zero play time (the shortest is 1 ms), so it seems to hold only videos that started playing |
| History | 31 days of logs; median 7,786 videos before a row | 3.35 days; median 245 videos before a row | Step and nearby exposure measure distance from three days of viewing, not from a viewer's past. Rows early in the log have almost no history |
| Viewers per video | About 150 random viewers for each of 7,583 videos | 61.8% of videos were shown to one viewer only | The video control does not exist for most videos (see "Setup") |
| Content vector | Caption and cover text, one sentence model | Frames, CLIP vision features from the dataset | A result is about how a video looks. The two runs share no video and no viewer |
| Creator id | Yes | No | The seen-creator flag in the H7 baseline cannot be built |
| Screen | `tab` field | None | Gate 0's screen check cannot be run |

### Setup, fixed before any score meets an outcome

Where a line is not mentioned here, the rule of the KuaiRand test applies as written, including its decision rules, its two-lines details and the 23 December decision to keep the H2 rule.

- **Rows.** Every row of the log is a candidate. There is no random flag to select on.
- **Development and held-out viewers.** 1,000 development viewers are fixed by a rule that reads nothing but the viewer id: the 1,000 ids whose SHA-256 of `segmm-development-v1:<id>` sorts lowest. The other 1,368 viewers are held out. Their rows are never scored against an outcome in this run. The development viewers have 388,125 rows; the held-out viewers have 513,990.
- **History.** Every distinct video with an earlier `time_ms` for the same viewer, from the start of the log. 96.3% of rows share their `time_ms` with another row of the same viewer (median batch 4), and the order inside a batch is not recorded. So a row never has a video of its own batch in its history, the same rule as KuaiRand's change 2.
- **Rows dropped.** A row is dropped if the viewer had already been shown that video, or if its history holds fewer than 30 videos. On the development viewers the two counts are 427 and 31,145, which leaves 356,553 rows from 960 viewers. A row is also dropped if its own video has no vector, or if fewer than 30 of its history videos have one. Those counts are reported when the vectors are read.
- **Outcome.** `y` = 1 if `playing_time` ≥ 3,000. Secondary: the rank of the watch ratio among videos of similar length. `wtd_effective_view` is not used: the page does not define it. It is 1 for 39.4% of rows and never 1 when `y` is 0.
- **Video vector.** The mean of a video's segment vectors, then L2-normalised, then centred: the mean of those unit vectors over all videos in the log is subtracted and the result is L2-normalised again. The reason was measured on the first 60,000 lines of the feature files, with no outcome involved. As shipped, two random lines have a cosine of 0.934 on average (1st to 99th percentile 0.856 to 0.974), because every vector shares one large direction. Without centring, the centre of any history is close to that shared direction, and step would measure how ordinary a frame looks. After centring the average is 0.001 (−0.586 to 0.627), and neighbouring lines keep a median cosine of 0.612. Neighbouring lines are probably frames of the same video; that can be checked only with the index file. Centring uses which videos are in the log and nothing else. The run with vectors as shipped is reported beside the main one (open decision S3).
- **No model is chosen.** The dataset ships one set of features, so there is no comparison of embedding models. The freeze records the SHA-256 of the five feature files and of the index file instead of a model checkpoint.
- **Controls.** The viewer's stay rate on their other rows. The video's stay rate among other viewers' rows. Log video length. Log depth. Both stay rates leave the row itself out and are computed over all 2,368 viewers. So the outcomes of held-out viewers enter the development run through these two controls, and in no other way.
- **Minimum for the video control.** The main analysis keeps a row only if at least 5 rows of its video belong to other viewers. That is 148,629 of the 356,553 kept development rows, on 28,887 videos. Five is about what the KuaiRand development run had (a mean of about 5 outcomes per video). A stay rate from 5 outcomes is noisy, so the control removes only part of what viewers share about a video. Three fixed checks are reported beside the main result: a minimum of 10 (93,839 rows), a minimum of 20 (51,291 rows), and all kept rows with the overall stay rate standing in where a video has no other viewer. This filter keeps the videos the recommender showed most.
- **Sessions, recent similarity, uncertainty.** As in the KuaiRand test: a session ends at a gap of 30 minutes; `r` uses the 5 most recent videos with an earlier request time in the same session; 1,000 bootstrap resamples of viewers; two-sided tests at α = 0.05.
- **H1 partner.** The other development viewer nearest in distinct videos shown.
- **H7 baseline.** The controls and the content-only probe on the same video vector. There is no seen-creator flag.
- **Folds.** Five folds split by viewer inside the development viewers.

### Rules that cannot be carried out as written

| Rule of the KuaiRand test | What blocks it on SegMM | Proposed for this run |
| --- | --- | --- |
| Test rows are random exposures | No row is random | Use every row and label every estimate descriptive |
| The video's stay rate among other viewers' random rows controls for what viewers share | 61.8% of videos have one viewer. 41.5% of rows have at least 5 rows from other viewers | The minimum of 5 above, with the three fixed checks |
| History runs from the first log day, over weeks | The log holds 3.35 days | Use what there is and state the limit. The 30-video minimum stays |
| H7's baseline has a seen-creator flag; the model choice is checked with a split by creator | No creator id | H7 runs without the flag. No split by creator |
| Two embedding models are compared on the probe | One set of features | No choice is made |
| Gate 0, captions: 90% of history videos have text | No text | The same 90% line, for history videos with a vector |
| Gate 0, screen | No screen field | Not run. Stated as a limit. 36.9% of rows play longer than the video lasts, which fits a feed that loops, but that is a guess |
| Gate 0, viewer ids can be found in the larger version | There is one version | Replaced by the split rule above |
| Gate 4 simulates the confirmatory size of 26,285 viewers | The held-out set is 1,368 viewers | Simulate 1,368 viewers |

Gates 1, 2 and 3 run as written. Gate 3 shuffles the video vectors across videos 20 times.

### Freeze

Before any score is joined to `playing_time`: the code commit, the SHA-256 of the five feature files and the index file, the pooling and centring rule, and the SHA-256 of the score file are written down and shown in the report.

### What this run cannot show

- **Cause.** The recommender chose every video. A link between step and staying can come from the recommender's own model of the viewer. H1 is the most exposed: the recommender picks videos near the viewer's own history, so own history can beat another viewer's history with no taste effect at all.
- **Pictures against captions.** The two runs differ in viewers, videos, dates, exposure rule, stay rate and history length as well as in the content vector. A difference between them cannot be put down to pictures.
- **Sound and words.** One frame every 5 seconds carries no audio and no caption.
- **A viewer's past.** Three days of history.
- **The first seconds.** A video shorter than 10 seconds has one or two frames. Staying 3 seconds is decided before the second frame.
- **Anything about the held-out viewers.** They are not analysed here.

### Open decisions for the owner

- **S1. The split.** Default: 1,000 development viewers by the hash rule, 1,368 held out. The other option is to use all 2,368 at once and have no clean set left for a later check.
- **S2. The minimum for the video control.** Default: 5 rows from other viewers, with 10, 20 and "all rows" reported beside it.
- **S3. Centring.** Default: centred vectors for the main run, vectors as shipped reported beside it. The other option is the reverse.
- **S4. The index file.** `SegMM_photoidframeid2lineid.json` (105 MB) maps each video to its lines in the feature files. Without it no video has a vector. Its download is not approved yet.

## Later tests

| Test | Data | What it adds | What blocks it |
| --- | --- | --- | --- |
| Own against other history, fully observed | [KuaiRec](https://kuairec.com/) small matrix: 1,411 users × 3,327 videos, 99.6% observed, CC BY-SA 4.0 | H1 with no gaps in who saw what; has age bands | Captions only. Exposure was not randomised |
| Image embeddings | [Tsinghua ShortVideo](https://github.com/tsinghua-fib-lab/ShortVideo_dataset): 10,000 users, 153,561 raw videos, watch time, age | The same tests on frames, with `harness/embed.py` | 3.2 TB. No licence stated. Not randomised |
| Content level | [SnapUGC](https://github.com/sunwei925/LMM-EVQA): 112,192 labelled videos, each with the share of viewers who stay past 5 s | H7 at the level of the video | No per-viewer data, so it cannot test H1, H2 or H5. No licence stated. 145 GB. The published best score (0.707) is on a hidden test set whose server has closed, so a comparison needs its own split |
| People | Feed Accent wave 1, [`study/`](study/) | H1 as an experiment: two age groups each see both groups' videos. H5 by randomised order | Not yet run |

These dataset details come from each dataset's own page or paper, as read on 21 December 2026. [`evidence-notes/datasets_and_baselines.md`](evidence-notes/datasets_and_baselines.md) lists what could not be verified.

## Parked

**Returning novelty (H4).** The old score was similarity to what the audience grew up on, minus similarity to what they see now.

- *What holds up.* People do return to media from their formative years, and more so as they age. This shows in Last.fm, Spotify and Nintendo play logs.
- *What does not.* In Spotify's nostalgia classifier, how a song sounds was the least useful signal. The listener's age when it came out was the most useful. So the effect follows the viewer's own past, not what the content resembles.
- *What a test would need.* The viewer's age and the era of the content, tested as age × era with the video held fixed. That separates "from my youth" from "looks old", because "looks old" is the same for every viewer. No public short-video dataset found has era labels.

`taste.returning()` stays in the code for the record. It is not part of the claim.

**The fixed band.** `taste.calibrate_band()` and `taste.band_fit()` implement the rival claim. They stay so the rival can be scored.

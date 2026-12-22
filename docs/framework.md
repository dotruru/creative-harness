# The moving step: framework and tests

22 December 2026. This page states the hypothesis, defines every quantity in it, and says what result would count against each claim. Nothing here has been tested yet, and no test code exists yet.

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
| History | `H` | The videos `v` was shown before `t` | Not built |
| Embedding | `e(x)` | A unit vector for `x` from one frozen model | `harness/embed.py` (images only) |
| Step | `s` | 1 − cosine between `e(x)` and the mean embedding of `H` | `taste.novelty(x, H)` |
| Nearby exposure | `f` | Mean cosine of `x` to its 5 nearest videos in `H` | `taste.familiarity(x, H)` |
| Depth | `n` | The number of videos in `H` | Not built |
| Recent similarity | `r` | Mean cosine of `x` to the last 5 videos `v` saw in the same session | Not built |
| Stay | `y` | 1 if `v` watched `x` for at least 3 seconds, else 0 | Not built |

Notes on these choices:

- **"How much they have seen" is nearby exposure `f`.** That is the primary reading. Depth `n` is a control and a secondary reading.
- **`k` = 5, the last 5 videos and the 3-second threshold are this project's choices.** The 3 seconds matches `stay3` in the human study. None of the three comes from a paper.
- **Step and nearby exposure are close relatives.** Both measure how dense the history is around the video. They come apart only when a history has several clusters: a video can be far from the centre and still sit inside one cluster. Li & Tuzhilin make the same point about centroid-only scores. If the two are too correlated in the data, part 3 cannot be tested with them (see Gate 1).
- **The embedding is a weak stand-in for what a person finds typical.** Centroid cosine tracked human typicality ratings at ρ = 0.015 to 0.146 for standard vision models and 0.265 for CLIP image embeddings ([Vemuri et al. 2024](https://arxiv.org/abs/2405.16128), preprint). No study compares embedding distance with human familiarity ratings for video.

## Hypotheses

The numbers H1 to H7 come from the earlier documents in this repo. H1, H5 and H7 keep their meaning. **H2 is redefined here.** In `evidence.md` and in `study/PROTOCOL.md`, H2 still means the fixed inverted U. H3 (hook against body) and H6 (faces against scenes) are not part of this framework.

| | Claim | Prediction | Counts against it |
| --- | --- | --- | --- |
| **H2** (headline) | The best step moves with nearby exposure | Staying peaks at a middle step, and the peak sits at a different step for low and high `f` | No middle peak, or a peak in the same place for low and high `f` |
| **H1** | Step is relative to the viewer | Scores from the viewer's own history predict staying better than scores from another viewer's history | No difference between own and other history |
| **H5** | Repeats wear out | Higher recent similarity `r` lowers staying, with `s` and `f` held fixed | A zero or positive effect of `r` |
| **H7** | The scores add something | Adding `s`, `f` and `r` improves held-out prediction over the baseline in "Baselines" | The gain's interval includes zero |
| H4 | Returning novelty | Parked. See "Parked" | — |

## The first test: KuaiRand random rows

**Why this dataset.** [KuaiRand](https://kuairand.com/) is the only public short-video log found with randomised exposure. From 22 April to 8 May 2022, Kuaishou replaced about 0.37% of recommended videos with a uniform draw from a pool of 7,583 videos. That gives 1,186,059 random exposures across 27,285 users (CC BY-SA 4.0). The counts and sizes in this section were read from the dataset's own page on 22 December 2026. The dates and the licence are as recorded in [`evidence-notes/datasets_and_baselines.md`](evidence-notes/datasets_and_baselines.md).

**Why random rows matter.** For the same users and videos, the mean watch ratio (time watched divided by video length) is 0.336 when the recommender chose the video and 0.133 when it was random ([audit preprint](https://arxiv.org/abs/2611.05006)). A test on recommender-chosen rows would mostly measure the recommender.

**What the design removes.** Each pool video is shown to about 150 random viewers. The video's stay rate among those viewers captures what all viewers share about it: quality, length, creator size. What is left is the match between this viewer and this video, which is what the claim is about.

### Which version of the data

| Version | Viewers | Random rows | Full history? | Size | Role |
| --- | --- | --- | --- | --- | --- |
| KuaiRand-1K | 1,000, sampled from 27K | 43,028 | Yes | 4.3 GB | Development |
| KuaiRand-27K | 27,285 | 1,186,059 | Yes | 46 GB | Confirmatory |
| KuaiRand-Pure | 27,285 | 1,186,059 | No. Logs for the 7,583 pool videos only | 194 MB | Not used. A viewer's history cannot be built from it |

The development run fits on a laptop. The confirmatory run does not: it needs about 50 GB of disk and caption embeddings for up to 32 million videos. Its real cost is measured on the development run.

### Setup

- **History.** For each random row, `H` is every video the viewer was shown before it, from 8 April, when the logs start.
- **Rows dropped.** A random row is dropped if the viewer had already been shown that video, or if `H` holds fewer than 30 videos. Both counts are reported.
- **Embedding.** KuaiRand has captions and cover text, and no video frames. The test embeds caption plus cover text with one multilingual sentence model. Two candidates, BGE-M3 and multilingual-E5-large, are compared on the development viewers. The one whose content-only probe (see "Baselines") has the higher held-out AUC is kept. That choice never looks at `s`, `f` or `r`.
- **Outcome.** `y` = 1 if `play_time_ms` ≥ 3,000. Secondary: the rank of the watch ratio among videos of similar length, because raw watch ratio depends on length.
- **Controls in every model.** The viewer's stay rate on their other random rows, the video's stay rate among other viewers' random rows, log video length and log depth `n`.
- **Sessions.** The log fields listed on the dataset's page include no session id. A session ends at a gap of 30 minutes or more.
- **Screen.** Kuaishou has a full-screen feed and a two-column grid, where a video plays only after a tap. Staying 3 seconds means different things on the two. The `tab` field marks the screen. Whether it separates them cleanly is checked at Gate 0, and the test uses full-screen rows only if it does.
- **Uncertainty.** 1,000 bootstrap resamples of viewers. Tests are two-sided at α = 0.05.

### Decision rules

**H2.**

1. Split confirmatory rows into thirds of `f`. The cut points are global, not per viewer.
2. In the low third and in the high third, run the two-lines test ([Simonsohn, read from his blog post](https://datacolada.org/62)): a logistic regression of `y` on step with a break at `c`, plus the controls. A middle peak means a positive slope below `c` and a negative slope above it, each significant, with `c` inside the middle 80% of the step range. A squared term is not used, because it can call a curve an inverted U when it only flattens.
3. Compare the two break points. Δ = `c` in the high third minus `c` in the low third, in standard deviations of step.

| Result | Reading |
| --- | --- |
| Middle peak in both thirds, and the 95% interval for Δ excludes zero | Moving step supported. The sign of Δ says which account holds |
| Middle peak in both thirds, and the 90% interval for Δ lies inside ±0.25 SD | The fixed sweet spot fits better |
| Middle peak in both thirds, neither of the above | Inconclusive on whether it moves |
| Middle peak in one third only | Partial. Reported as such, and counted as support for neither claim |
| Staying only falls as the step grows | Familiar wins. There is no best step |
| Staying only rises as the step grows | Novel wins. There is no best step |
| No relation | These scores do not carry the signal, at least in caption embeddings |

**H1.** Score every row a second time against the history of another viewer: the one nearest in depth `n`, never the same viewer, drawn with a fixed seed. Fit both versions with 5 folds split by viewer. H1 is supported if the 95% interval for the difference in held-out log-loss excludes zero in favour of own history.

**H5.** Add `r` to the H2 model. H5 is supported if its coefficient is negative and the 95% interval excludes zero. The same model is also run with similarity to the previous video alone, which is the version the human study registers.

**H7.** Add `s`, `f` and `r` to the baseline. H7 is supported if the 95% interval for the gain in held-out log-loss excludes zero. The gain in AUC is reported beside it.

The ±0.25 SD margin, the 30-video minimum and the 30-minute gap are this project's choices. They can be changed on the development viewers and not after the freeze.

### Gates before the confirmatory run

All are checked on the development viewers only.

0. **Data.** At least 90% of history videos have a caption. The `tab` field separates the full-screen feed from the grid. The 1,000 development viewers can be identified in 27K, so they can be left out of the confirmatory run. If they cannot, they stay in and that is reported as a limit.
1. **Separation.** The rank correlation between `s` and `f` must be 0.8 or lower in absolute value. If it is higher, `f` is replaced once by the share of the 10 most recent history videos that lie within a fixed distance of `x`, which is the version Li & Tuzhilin ran in production. If that also fails, H2 is reported as not testable with these scores, and H1, H5 and H7 go ahead.
2. **Coverage.** Each third of `f` must hold rows across the middle 80% of the step range.
3. **Placebo.** With embeddings shuffled across videos, the 95% interval of every effect must include zero.
4. **Power.** Plant a shift of 0.5 SD in simulated outcomes built from the development rows, and count how often the H2 rule finds it at the confirmatory sample size. If that is under 80%, the confirmatory run is labelled underpowered before it starts.

### Rules for the run

1. **Split by viewer.** The 1,000 viewers in KuaiRand-1K are the development set. Every choice is made there. The other viewers in 27K are used once.
2. **The same 7,583 videos are on both sides.** The result therefore speaks to new viewers of these videos, not to new videos. As a check, the pool is split in half by hashing the video id, and the H2 reading is reported for each half.
3. **Freeze before joining.** The code commit, the model checkpoint, the history rule and the score file are fixed, and the score file's hash is posted, before any score is joined to `play_time_ms` for the confirmatory viewers.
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

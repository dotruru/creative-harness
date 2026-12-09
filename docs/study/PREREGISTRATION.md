# Feed Accent, wave 1: preregistration (draft)

Draft 0.2, 2026-12-09. To be posted on OSF in two stages:

- **Stage 1, Mon 4 Jan 2027, before any participant data exists:** sections B.1–B.3 and the reference-set rules, seeds and gate thresholds. This fixes how the audiences' feeds are built before anyone pastes a link.
- **Stage 2, Tue 19 Jan 2027, before the main study:** the full document, with the frozen stimulus list, score file hashes, the app version and the playback mode filled in.

Part A is the short AsPredicted-style summary. Part B follows the OSF Preregistration template. Part C maps every item of the 14-item checklist in the round-1 methods critique (kept privately) §6 to where it is answered. Items marked **[at freeze]** are rules fixed now whose values (hashes, IDs) are produced by the rule on the date shown.

---

## Part A: AsPredicted summary

**1. Have any data been collected for this study already?**
No. Stage 1 is posted before the seeding task. Stage 2 is posted after the seeding task and the pilot (16 people), whose outcome data on H1 is never analysed, and before the main study.

**2. What's the main question being asked or hypothesis being tested?**
Within one topic (food), does a short video's audience-relative visual familiarity change that audience's decision to keep watching? H1b: the more a video resembles the 18–24 feed relative to the 40–55 feed, the larger the 18–24 group's advantage over the 40–55 group in staying past 3 s (a positive `viewer × d` interaction). H1a, a manipulation check: each segment stays longer on videos from its own creator sphere.

**3. Describe the key dependent variable(s) specifying how they will be measured.**
`stay3`: 1 if the participant kept watching for at least 3.0 s of playback, measured from the first `playing` event of TikTok's embed player, with time spent buffering or paused subtracted; else 0.

**4. How many and which conditions will participants be assigned to?**
Two between-person segments (18–24, 40–55), recruited separately. Within person, each participant sees a random, pool-balanced order of 80 stimuli (40 from each segment's creator sphere) for a fixed 8 minutes. The order is built from randomly assigned "similar" and "dissimilar" triplets (for H5).

**5. Specify exactly which analyses you will conduct to examine the main question/hypothesis.**
Binomial GLMM in R (lme4::glmer): `stay3 ~ viewer * d + viewer * pool + pos_z + logdur_z + (1 + d + pool | participant) + (1 + viewer | video)`, with viewer and pool coded ±0.5 and d the within-pool standardised relative familiarity. H1b: `viewer:d` > 0, one-sided α = .05. H1a: `viewer:pool` > 0, one-sided α = .05. Smallest effect of interest b = 0.3; if H1b is not supported, TOST against ±0.3 using the 90% CI.

**6. Describe exactly how outliers will be defined and handled, and your precise rule(s) for excluding observations.**
Participants: failed both instructed checks; recognition 4/8 or fewer correct; fewer than 10 analysable trials; idle runs covering more than half the feed; repeat or earlier-study participants. Trials: autoplay error or never played; startup delay > 2 s; > 1 s buffering in the first 3 s; page hidden or landscape during the trial; cut off by the timer with < 3 s played; auto-advanced inside an idle run; stimulus deleted mid-study. No outlier rule on dwell itself, because `stay3` is binary.

**7. How many observations will be collected or what will determine sample size?**
Recruit in batches until 55 participants per segment pass the exclusions (110 in all) or £400 is spent on the main study, whichever comes first. Expected recruitment: about 122.

**8. Anything else you would like to pre-register?**
Secondary H5 (similarity to the previous video lowers staying; two-sided, Holm). Robustness models (§B.5.6). All other analyses are exploratory and labelled as such.

**9. Name.** Feed Accent, wave 1: audience-relative familiarity and the first-seconds decision in short video.

---

## Part B: OSF Preregistration

### B.1 Study information

**Title.** Feed Accent, wave 1: audience-relative familiarity and the first-seconds decision in short video.

**Authors.** [RESEARCHER NAME], independent researcher, UK. [Collaborator, if any.]

**Description.** People see different short videos depending on who they are, and the theory behind this study holds that taste is accumulated exposure: what holds attention is partly what already looks familiar. Previous work found that typicality raises likes on TikTok, but it measured typicality against a whole platform or trend and used likes, not watching. This study measures familiarity against two specific audiences' own feeds, within one topic, and relates it to the first-seconds decision to keep watching in a controlled phone feed. Because every video is seen by both audiences, anything about a video that affects both audiences equally cancels out of the test.

**Hypotheses.**

| | Statement | Direction | Test | Role |
| --- | --- | --- | --- | --- |
| H1a | Each segment is more likely to stay past 3 s on videos from its own creator sphere | `viewer:pool` > 0 | One-sided, α = .05 | Manipulation check |
| H1b | Within a pool, the 18–24 minus 40–55 gap in staying grows with the video's relative familiarity to the 18–24 feed (d) | `viewer:d` > 0 | One-sided, α = .05; SESOI 0.3; TOST if not supported | **Confirmatory** |
| H5 | Higher similarity to the previous video lowers staying past 3 s | `simprev_z` < 0 predicted | Two-sided, α = .05, Holm across the secondary family | Secondary |

Everything else (novelty curve shape, hook vs body, sound and text familiarity, faces vs scenes, likes, videos seen) is exploratory.

### B.2 Design plan

**Study type.** Experiment. The viewer × video pairing and the order of videos are randomised. Segment membership is not manipulated, and video properties are not manipulated, so only `viewer × d` (identified by the crossed design) and H5 (identified by randomised order) are read causally.

**Blinding.** Participants are not told the hypothesis until the debrief (true but partial cover: "how people browse short videos"). The analysis is run by script on a dataset frozen after exclusions. Aru does not look at outcome data during collection.

**Study design.** 2 segments (between) × 80 stimuli (within, as far as each person's swiping reaches) in a fixed 8-minute phone feed.

**Randomisation.** Each participant's order is a permutation of the 80 stimuli generated from a seed derived from their random participant code. It is built from triplets; each triplet is "similar" or "dissimilar" with probability .5. In a similar triplet, items 2 and 3 are drawn at random from the 25% of remaining stimuli most similar (CLIP cosine) to the previous item; in a dissimilar triplet, from the least similar 25%. At every prefix, the counts from the two pools differ by at most 2. Two fixed warm-up videos come first. Instructed-check clips are inserted as the first card after 150 s and after 330 s of feed time.

### B.3 Sampling plan

**Existing data.** Registration prior to creation of data (stage 1) and prior to the main study's data (stage 2).

**Data collection procedures.**

- Platform: Prolific. Filters: UK residence; age 18–24 or 40–55 (separate studies); mobile device only; TikTok among social media used; approval rate ≥ 95%; excluded if in the seeding task or pilot. In-study screener: food videos in feed at least weekly (screen-out payment).
- Payment: £2.10 for about 14 minutes (£9/h). Excluded participants are paid unless they did nothing.
- Device: phone only, enforced by Prolific's filter and an in-app gate (touch, coarse pointer, portrait, short side ≤ 500 CSS px, mobile browser signal). Sound check with a typed word from an HTML video clip.
- Playback: TikTok embed player (`tiktok.com/player/v1/{id}`) with description, music info, controls and related videos turned off. Playback mode (sound on swipe, Android-only, or tap-for-sound) chosen from a device test in December and recorded here **[at stage 2]**.
- Dates: seeding 5 Jan 2027; pilot 14–15 Jan; main 20–22 Jan.

**Reference sets (the audiences' feeds).**

- Seeding: 25 people per segment paste 6 links each to food videos from their For You feed in the last 7 days. Links are resolved to video IDs; raw links are discarded.
- Creators in both segments' seeds are "shared": kept in both N, never supply stimuli. Each segment's other creators are split at random (seed **20270105**) into N-creators (2/3) and stimulus creators (1/3).
- N for a segment = its pasted videos (excluding any by its stimulus creators) + its N-creators' posts from 23 Nov 2026 to 3 Jan 2027, 5–90 s, at most 8 per creator. N_A and N_B are subsampled to equal size, min(|N_A|, |N_B|, 500).
- Gate 0: each N ≥ 300 items from ≥ 80 creators, or a 10-person top-up seeding round.
- Gate 1: mean AUC ≥ **0.65** over 20 creator splits for telling held-out N_A from held-out N_B items using D. If it fails, the pair switches to food, UK vs US, aged 25–40, and this registration is amended before any feed data exists.
- Frozen ID lists `N_A.txt`, `N_B.txt` and their SHA-256 hashes **[at freeze, 13 Jan]**.

**Stimuli.**

- Population for pool X: TikTok videos posted 4–12 Jan 2027 by segment X's stimulus creators, 10–45 s, public and playable in the embed player on 13 Jan, passing content screening.
- Content screening (done before scores are seen): no apparent minors; nothing graphic, sexual or showing injury; no diet, weight, body-image, medical or supplement content; no alcohol, gambling, financial products or paid courses; nothing political; nothing explicitly seasonal; no paid partnerships or ads; no slideshows.
- If fewer than 60 eligible per pool: widen to 60 s, then extend posting to 14 Jan, then top-up seeding, stopping at the first that works.
- Sampling: within each pool, 5 equal-count bins of own-segment novelty; 8 per bin at random (seed **20270113**); at most 2 per creator; 40 per pool, 80 in all. 16 anchors (8 per pool, stratified by bin). 20 lures for the recognition probe from creators in neither stimulus set.
- Deleted stimuli: removed from the app on discovery; all their trials dropped. Reported with the count.
- Frozen `stimuli_wave1.csv` (IDs, pool, anchor flag, every score and covariate) and its hash **[at freeze, 13 Jan]**.

**Sample size.** 55 analysable participants per segment (110). 80 stimuli.

**Sample size rationale.** Simulation (`power-sim/power_sim.py`; assumptions: base rate 60%, participant and video intercept SDs 1.0, participant slope SD 0.2, video × segment SD 0.4) gives, for 110 people seeing about 36 videos each, power of 0.64 (min-F′, conservative) to 0.85 (by-video, liberal) for b = 0.3 at two-sided α = .05. The full-design simulation at the preregistered one-sided α = .05 gives about 0.88 for a calibrated GLMM and 0.74 for min-F′ (§B.5.5). The budget (about £500 on Prolific) sets the ceiling. The SESOI is resource-based and stated as such. A simulation of the full design and the Python cross-checks is in `analysis/simulate_and_fit.py`; its calibration is reported in §B.5.5. Pilot data is used only for operational numbers (session length, videos per person, technical loss) and not to set the sample size.

**Stopping rule.** Recruit in batches of about 20, balanced across segments and times of day, until 55 per segment pass the exclusions or £400 is spent on the main study. Exclusion status is computed by script during collection. No outcome data is examined until collection ends.

### B.4 Variables

**Manipulated / assigned.**

- `viewer`: segment, +0.5 = 18–24, −0.5 = 40–55 (assigned by recruitment)
- `pool`: +0.5 = stimulus from the 18–24 creator sphere, −0.5 = from the 40–55 sphere (crossed with viewer)
- order and triplet type (randomised)

**Measured: primary outcome.**

- Dwell clock starts at the trial's first `onStateChange = 1` (playing). Buffering-corrected dwell = swipe time − first playing − time in buffering (state 3) − time paused by the participant.
- `stay3` = 1 if buffering-corrected dwell ≥ 3.0 s.
- Loops are counted from `onCurrentTime` wrapping to 0. A video that has played for twice its duration advances automatically and is flagged `auto_advanced`; dwell is censored there.
- The trial in progress at 8:00 is flagged `ended_by_timer`.

**Measured: secondary outcomes.** Discrete-time swipe hazard (0.5 s bins, first 10 s); completion (dwell ÷ duration, capped at 1); loops.

**Measured: other.** Recognition (8 items, 4 old from trials with ≥ 3 s dwell, 4 lures); rated familiarity and wanting (1–7) on 8 stimuli the participant did not reach; daily short-video time; food-video frequency; sound on throughout; technical problems (tick boxes); phone type; likes (double-taps); videos seen.

**Indices: the familiarity score (primary).**

| Item | Value |
| --- | --- |
| Embedder | CLIP ViT-L/14, OpenAI weights via `open_clip` (`ViT-L-14`, `openai`) |
| Frames | 1 fps over the whole video, letterboxed to square on black, resized to 224 |
| Pooling | L2-normalise frames, mean-pool, L2-normalise |
| Score | fam(x, R) = mean cosine to the k = 5 nearest items of reference set R |
| Standardisation | z(x) = (fam(x, R) − mean fam of held-out N items) / SD, with a creator-level 80/20 split of N, averaged over 20 splits (seed **20270106**) |
| Predictor | D = z_A − z_B; d = D standardised within pool |
| Novelty (strata) | 1 − cosine to the normalised centroid of R, standardised the same way |
| Code | Scoring module commit hash, creative-harness commit hash, model checkpoint hashes **[at freeze]** |

**Indices: secondary scores** (Holm-corrected among themselves; never confirmatory). DreamSim familiarity on the same frames; hook familiarity (CLIP, 0–3 s frames); same-sound flag (sound ID matches any item in that segment's N); caption familiarity (all-MiniLM-L6-v2).

**Covariates per stimulus.** Duration; log follower count; views at freeze (sensitivity only); face present and largest face area (detection only); on-screen text present (detection only); audio type (speech / music / trending sound; human-coded); presenter's apparent age band (none or hands only / under 30 / 30–50 / over 50; human-coded, never model-inferred); spoken accent (UK / US / other / none; human-coded); cut rate; motion energy; posting date; technical quality (VQA) if it runs on the laptop.

**Reported correlations.** Familiarity vs novelty within each segment; D for pool A vs pool B stimuli.

### B.5 Analysis plan

**B.5.1 Confirmatory model (H1a and H1b).**

```
stay3 ~ viewer * d + viewer * pool + pos_z + logdur_z
        + (1 + d + pool | participant) + (1 + viewer | video)
```

Binomial, logit link, `lme4::glmer` with Laplace approximation and the `bobyqa` optimiser (maxfun 2e5). `pos_z` = trial position, `logdur_z` = log duration, both standardised over analysed trials. Script: `analysis/confirmatory.R`, to be run on simulated data and uploaded before stage 2.

**B.5.2 Convergence fallback.** If the fit is singular or gives a convergence warning, simplify in this order and use the first clean fit: (1) remove random-effect correlations; (2) remove the participant slope on pool; (3) remove the participant slope on d. The video slope on viewer is never removed. If none converges, fit the full model with `glmmTMB`.

**B.5.3 Inference criteria.**

- H1b and H1a: Wald z, one-sided α = .05, equivalent to the 90% CI lower bound > 0.
- SESOI: b = 0.3 on `viewer:d` (log-odds per SD of d; about a 7-point gap in the share who stay past 3 s at a 60% base rate).
- Decision table on the 90% CI for `viewer:d`: lower bound > 0 → supported; within (−0.3, 0.3) → equivalent to zero (TOST, α = .05); upper bound < 0.3 otherwise → not supported, any positive effect is smaller than the SESOI; otherwise → inconclusive.
- A 90% profile-likelihood interval is also computed. If it and the Wald interval lead to different conclusions, the profile interval decides.
- H5 and the three secondary outcomes for H1b form the secondary family, Holm-corrected at α = .05.
- Software: R ≥ 4.4, lme4 ≥ 1.1-35, glmmTMB ≥ 1.1-10; versions recorded by `sessionInfo()`.

**B.5.4 Secondary H5.**

```
stay3 ~ simprev_z + meansim_z + pos_z + logdur_z
        + (1 + simprev_z || participant) + (1 | video)
```

`simprev` = CLIP cosine to the previous stimulus in that participant's feed; `meansim` = the video's mean similarity to all other stimuli. Trials straight after a warm-up or check clip are excluded from this model. Two-sided, Holm.

**B.5.5 Python cross-check and its calibration.** Python cannot fit the confirmatory model by maximum likelihood with crossed random slopes. The R model is therefore primary. `analysis/simulate_and_fit.py` fits statsmodels' `BinomialBayesMixedGLM` (variational Bayes, independent crossed variance components), a two-way cluster-robust logistic GLM, a participant-clustered GEE and min-F′ on simulated waves, and measures each method's false-positive rate and power over 100 simulated waves per condition:

| Method (Python, statsmodels 0.15) | False-positive rate (true b = 0) | Power (true b = 0.3) | Notes |
| --- | --- | --- | --- |
| `BinomialBayesMixedGLM`, variational Bayes | **0.09** | 0.93 | Unbiased (mean estimate 0.296) but its posterior SD (0.078) understates the true spread of estimates (0.092–0.105). **Not usable for inference.** |
| Logistic GLM, two-way cluster-robust SEs (participant and video) | **0.04** | 0.89 | Calibrated. Population-averaged, so its coefficient is attenuated; used for sign and significance only. **The Python cross-check.** |
| GEE clustered on participant only | 0.06 | 0.90 | Ignores the video crossing; slightly anticonservative. Not used. |
| min-F′ (by participant + by video) | 0.00 | 0.74 | Very conservative lower bound |

100 simulated waves per row, one-sided α = .05, about 34 videos per person (simulated fixed-time feed), 110 analysable. The empirical SD of the conditional estimate (about 0.10) implies that a correctly calibrated GLMM has power of about 0.88 for b = 0.3 under these assumptions, and, if the true effect is zero, about a 0.89 chance of the 90% CI landing inside ±0.3 (equivalence). These depend on the variance assumptions; the pilot checks the video-intercept variance and base rate.

A Python result may be reported only as a cross-check, and only for methods whose simulated false-positive rate is at or below about .05. On these results that is the two-way cluster-robust GLM.

**B.5.6 Robustness analyses** (reported in full, not confirmatory):

1. Add `viewer ×` presenter age band, face present, spoken accent, log followers and audio type.
2. Refit on the no-face subset.
3. DreamSim familiarity in place of CLIP.
4. Exclude participants who report the sound was not on throughout.
5. Discrete-time swipe hazard with the same fixed and random terms plus a natural spline of time (4 df).
6. Two-way cluster-robust logistic GLM (population-averaged; sign and significance only).

**B.5.7 Data exclusion.** As in Part A, question 6, and `PROTOCOL.md` §13. Exclusions are applied by script, and the analysis dataset is frozen (with its hash) before the confirmatory script runs. Counts at every step are reported in a flow diagram.

**B.5.8 Missing data.** No imputation. A participant who leaves early keeps their analysable trials if they have at least 10 and pass the checks they reached; otherwise they are excluded. Trials missing a `playing` event are excluded as technical failures.

**B.5.9 Exploratory analyses** (labelled as exploratory): novelty curve shape (two-lines test and spline; for pooling later); hook vs body familiarity; sound-ID and caption familiarity; recognition by familiarity; likes; videos seen; convergent validity, `rating ~ fam_own_z + fam_other_z + (1 | participant) + (1 | video)`, with the prediction that the own-segment coefficient is larger.

### B.6 Other

**Multi-wave plan.** Wave 2 (about March) is a direct replication of H1 with a fresh random stimulus sample from the same population definition, preregistered separately. H2, H4 and H6 accumulate across waves. H2 is tested on pooled waves with the two-lines test and a spline against numeric band edges registered before wave 2, at looks after waves 3, 4, 5 and 6 with O'Brien–Fleming α-spending (Lan–DeMets), overall α = .05. The maximum pooled sample is 6 waves (about 660 analysable participants and about 400 stimuli). 16 anchor videos recur in every wave to measure drift.

**Deviations.** Every change to this plan, however small, is logged with its date and reason in `DEVIATIONS.md` and reported in the results. Score bugs found after the freeze are fixed in a second, clearly labelled analysis; the confirmatory analysis uses the frozen scores.

**Ethics and data.** Independent ethical review by [REVIEWER NAME AND ROLE] (described as such, not as approval) or institutional approval [reference], whichever applies. ICO registration [number]. Consent text: `CONSENT.md`. Open data (anonymised trials, scores, video IDs only) on OSF after the withdrawal date.

**Non-commercial statement.** This study is non-commercial research. Its corpus, analysis copies and scores are not used for client work, products, paid services or work samples. Stimuli are shown only through TikTok's official embed player. Analysis copies are made under CDPA s29A, kept locally and deleted after feature extraction.

---

## Part C: the 14-item checklist (the round-1 methods critique §6)

| # | Checklist item | Filled in at |
| --- | --- | --- |
| 1 | Hypotheses with direction and SESOI; H1b confirmatory, H1a manipulation check, H5 secondary, rest exploratory | B.1 table; B.5.3 (SESOI 0.3) |
| 2 | Audiences, screeners, target N, stopping rule, payment | B.3 "Data collection procedures", "Sample size", "Stopping rule" |
| 3 | Reference sets: source, dates, size, creator counts, disjointness, AUC gate threshold, frozen ID lists or hashes | B.3 "Reference sets" (Gate 0 ≥ 300 items / ≥ 80 creators; Gate 1 AUC ≥ 0.65; hashes at freeze) |
| 4 | Score computation: embedder, checkpoint, frame rule, pooling, k, standardisation, band edges, code commit | B.4 "Indices" table. Band edges: not used in wave 1 (no band-based test); numeric edges are registered before wave 2 for H2 (B.6) |
| 5 | Stimuli: population, novelty bins, seed, final IDs with scores, anchors, screening, deletion rule | B.3 "Stimuli" (seed 20270113, 5 bins × 8, 16 anchors, file hash at freeze) |
| 6 | Procedure: fixed feed time, warm-ups, randomisation incl. H5 runs, check positions, sound and device gates | B.2 "Randomisation"; B.3 "Data collection procedures" |
| 7 | Outcome definitions: dwell start, buffering subtraction, 3 s threshold, censoring cap, loops | B.4 "Measured: primary outcome" |
| 8 | Exclusions: participant and trial level | Part A Q6; B.5.7 |
| 9 | Models: formulas, random effects, convergence fallback, software, sidedness, α, Holm | B.5.1–B.5.4 |
| 10 | Inference for nulls: TOST ±0.3 | B.5.3 decision table |
| 11 | Covariates with definitions | B.4 "Covariates per stimulus"; B.5.6 |
| 12 | Analysis script run on simulated data and uploaded | B.5.1 (`confirmatory.R`, to run before stage 2); B.5.5 (`simulate_and_fit.py`, run) |
| 13 | Multi-wave plan: accumulating hypotheses, maximum sample, sequential design | B.6 "Multi-wave plan" |
| 14 | Deviations log | B.6 "Deviations" |

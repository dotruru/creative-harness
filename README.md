# Creative Harness

A Python engine that takes a brief and an audience segment and returns one finished piece of content, together with a readable record of every creative decision behind it. Each option in that decision tree is scored against media the audience has actually seen, so you can see why the harness kept one idea and cut another.

The thesis it tests is that taste is accumulated exposure. People like what is familiar up to a point, what grabs them is a small, acceptable step away from it, and a lot of what feels new is something they met years earlier. The harness turns that into three measured scores, **familiarity**, **novelty** and **returning novelty**, and aims for the sweet spot between them rather than the maximum of any one.

I started it for the fal × 36 Labs hack. I didn't end up going, so it's now an open study and a harness I keep building.

## Status

This is a design plus a partial build. Read it as "here is the whole system, and here is how much of it runs today".

| | Task | State |
| --- | --- | --- |
| 1 | Contracts, config and decision trace (with budget cap) | done |
| 2 | Model gateway: fal + OpenRouter, retries, budget check, fake mode | done |
| 3 | Embeddings (OpenCLIP, DreamSim, DINOv2) and taste scores | done |
| 4 | Band calibration (the sweet spot) and Eval 1 | done |
| 5–14 | Intake and reference collection, planner tree, exploration, critic panel, selection, render, video checks, revision loop, viewer, blind-vote eval | planned |
| – | Attention corpus: Monid collection, store, creator-relative outcome (`harness/corpus/`) | done |

The 116 fast tests pass offline (`HARNESS_FAKE=1`), and the 4 slow tests download the real embedding models and pass on Apple Silicon (`mps`).

## Read in this order

1. [`docs/design.md`](docs/design.md): the system design. It covers intent, goals and anti-goals, architecture, data contracts and the evals that would show it beats a plain prompt.
2. [`docs/research.md`](docs/research.md): the evidence behind each choice, from mere-exposure and optimal-novelty research to embedding models, multi-family judging and pairwise ranking.
3. [`docs/superpowers/plans/2026-11-28-creative-harness.md`](docs/superpowers/plans/2026-11-28-creative-harness.md): the build plan, 14 test-first tasks with exact interfaces.

[`CLAUDE.md`](CLAUDE.md) and [`PROMPT.md`](PROMPT.md) are the instructions the build agent works from.

## What it rests on

Every component is built on published work. The full review is in [`docs/research.md`](docs/research.md), with around 150 sources. Where a step is my own proposal rather than a finding, it says so.

**The three taste scores** (`harness/taste.py`)

- *Familiarity* is similarity to what the audience sees now. Liking rises with exposure and then falls, an inverted U across 268 curves in [Montoya et al.'s 2017 meta-analysis](https://researchportal.murdoch.edu.au/esploro/outputs/journalArticle/A-re-examination-of-the-mere-exposure/991005635870307891), and exposure works relative to the stimuli around it ([Mrkva & Van Boven](https://par.nsf.gov/servlets/purl/10198302)), so it is measured against the feed rather than in the abstract. The mechanism is ease of processing ([Reber, Schwarz & Winkielman 2004](https://pages.ucsd.edu/~pwinkielman/reber-schwarz-winkielman-beauty-PSPR-2004.pdf)).
- *Novelty* is distance from the typical item, the mean embedding of the feed. [Askin & Mauskapf (2017)](https://knowledge.insead.edu/strategy/what-makes-a-number-one-hit-7186) found Billboard songs that were a little different from the previous year's charts did best, and [Minegishi & Shimojo (2026)](https://library.imaging.org/jpi/articles/9/0/000401) found the same inverted U for images using 1 − cosine to a mean feature vector. Berlyne's arousal curve, where moderate novelty pleases most, is [reviewed here](https://frontiersin.org/articles/10.3389/fnhum.2016.00536/full).
- *Returning novelty* is similarity to what the audience grew up on, minus similarity to what they see now. Preferences lock in around a [reminiscence bump near age 14](https://dro.dur.ac.uk/32107), confirmed in a [study of nearly 2,000 people in 84 countries](https://www.jyu.fi/en/news/global-study-shows-why-the-songs-from-our-teens-leave-a-lasting-mark-on-us), and [Martindale's theory of aesthetic evolution](https://sites.ualberta.ca/~dmiall/Computing/Readings/Martindale_1986.pdf) explains why styles come back. Combining the two into one score is my proposal and is untested.

**The sweet spot** (`harness/taste.py`, `harness/evals.py`)

- Several of the studies above find an inverted U, each for a different variable: Montoya et al. for liking against repeated exposure (not novelty), the [Frontiers 2016 study](https://frontiersin.org/articles/10.3389/fnhum.2016.00536/full) for beauty against complexity after controlling for familiarity, Askin & Mauskapf for chart success against typicality, and Minegishi & Shimojo for liking against distance from a mean image vector. A [review of 57 music-preference studies over 115 years](https://researchers.westernsydney.edu.au/en/publications/back-to-the-inverted-u-for-music-preference-a-review-of-the-liter/) (Chmiel & Schubert) found only two fully incompatible with it. None of them gives a peak that can be reused for a new audience, so the harness sets the band from the audience's own data: from the 75th percentile of novelty for held-out items of their feed to the 25th percentile for off-topic images. Band fit is 1 inside the band and falls linearly to 0 one band width outside, and a band that collapses is flagged so the run can log it. Applying these curves to embedding novelty, the percentiles and the fall-off are my proposal and are untested against human preference. The low side barely penalises copying the feed: on the test data the most typical feed item still scores 0.84, and an exact copy of the feed's average scores 0.74.
- *Eval 1* checks that held-out items from the feed score as more familiar, and less novel, than off-topic images, and reports the share of pairs that come out the right way round. Keeping evaluation separate from what is being evaluated is in the spirit of the [harness survey's advice to separate internal critics from external evaluators](https://arxiv.org/pdf/2610.40191). The eval itself is part of my proposed eval plan in research.md, not taken from one paper, and familiarity as the mean cosine to the 5 nearest feed items is my own formula.

**Measuring** (`harness/embed.py`)

- [DreamSim](https://github.com/ssnl/dreamsim) for "does it look like their feed?" It agrees with human similarity judgments 96.2% of the time, above CLIP and DINO alone.
- CLIP ViT-L/14 for "does it mean the same thing?", and DINOv2 for comparing whole sets ([Stein et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/0bc795afae289ed465a65a3b4b1f4eb7-Abstract-Conference.html)).
- [Vendi Score](https://arxiv.org/html/2210.02410v2) for how spread out the ideas are.

**Generating and judging** (planned)

- Ideas come from two or three model families, because [NoveltyBench](https://arxiv.org/abs/2504.05228) found every leading model less diverse than human writers and larger models often less diverse still, and [IDEAFix](https://arxiv.org/pdf/2606.00875) found models converge on the same ideas.
- Agents revise independently after feedback, since [LLM Review](https://arxiv.org/abs/2601.08003) found shared critique flattens creative output.
- The critic panel is a jury of different families ([PoLL](https://arxiv.org/pdf/2404.18796v1)) that compares candidates in pairs instead of scoring them, because on the [Visual Aesthetic Benchmark](https://arxiv.org/abs/2605.12684) the best model solves 26.5% of tasks against 68.9% for human experts, and scalar scores match experts' own comparisons poorly.
- The hook checks use [motion onset](https://pubmed.ncbi.nlm.nih.gov/12930472/), which captures attention where continuous motion doesn't, plus [curiosity as an information gap](https://arxiv.org/pdf/1806.04212) and the [six core emotional arcs](https://arxiv.org/abs/1606.07772v3) for story.
- The loop of planner, generator and evaluator follows [Anthropic's harness design for long-running apps](https://anthropic.com/engineering/harness-design-long-running-apps). [AdProducer](https://arxiv.org/html/2611.31466) is the closest prior art for brief-to-video.

## Rules the harness never breaks

- No LLM produces the taste numbers. They come only from embeddings and numpy in `harness/taste.py`.
- The critic panel uses vision models from families other than the planner's, and judges every pair in both orders, so a flip counts as a tie.
- Every option in the tree carries a reason, and every kept or cut option carries the reason for that.
- The budget cap is checked before every paid call.

## Run it

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'
cp .env.example .env               # add your FAL_KEY for real runs

HARNESS_FAKE=1 .venv/bin/pytest    # fast tests, no network
HARNESS_FAKE=1 .venv/bin/pytest -m slow   # downloads CLIP, DreamSim, DINOv2
```

Scraped reference media stays under `runs/<run_id>/refs/`, which is gitignored and never published.

## Attention corpus

The harness's new direction is a continuous study of what holds attention in short video for different audiences. `harness/corpus/` collects the field data for it, in two separate parts:

- **An exploratory topic corpus.** For each content topic in [`corpus/topics.yaml`](corpus/topics.yaml), it runs newest-first TikTok searches through Monid's free endpoints. It then fetches each creator's recent videos as a baseline and their follower counts, and takes fresh snapshots of every video's counts about 1, 3 and 7 days after posting. Food is sampled deeper (`weight: 3`), because the first lab wave holds the topic at food and varies the audience.
- **Audience feeds.** Links that consenting participants paste from their own feeds are imported by audience segment and kept apart from the search results (`import-audience`).

```bash
python -m harness.corpus collect --topic all --budget 40   # one pass, at most 40 Monid calls
python -m harness.corpus status                            # counts per topic and segment, calls used
python -m harness.corpus import-audience seed.csv --segment food_18_24 --batch seed-1
python -m harness.corpus export --out release/             # video ids only, for publication
python -m harness.corpus embed <video_id>                  # TikTok's official embed player URL
```

The key is read from `MONID_API_KEY` or the macOS Keychain. Every run sends `maxCost: 0`, and a local ledger keeps the free tier's limits of 50 calls an hour and 200 a day. It also counts runs made elsewhere, read from Monid's run list. Every video keeps its creator id, its posting and collection times and how it was found, so lab stimuli can later be kept creator-disjoint and time-disjoint from the audience feeds. Stimuli are played through TikTok's official embed player and never re-hosted.

The outcome in `harness/corpus/metrics.py` compares each video's views and likes with the same creator's median. This within-creator design removes follower count ([Ling et al. 2021](https://arxiv.org/abs/2111.02452)). It is still a proxy shaped by reach, not a measure of attention: views record the algorithm's distribution decision ([Chaney, Stewart & Engelhardt 2018](https://arxiv.org/abs/1710.11214)), and watch time is not public for other people's videos.

The data stays in `corpus/data/`, which is gitignored. Releases hold video ids only, with no handles, URLs or captions. Nothing is collected while logged in, and no video files are redistributed. [`PRIVACY.md`](PRIVACY.md) covers what is kept, the legal basis and how to opt out.

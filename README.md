# Creative Harness

My guess about why some short videos hold you and others get swiped in a second, written down so it can be proven wrong.

> Taste is accumulated exposure: what grabs a viewer is a small step away from what they have seen, and the right size of step changes with how much they have seen.

Say you've watched 200 pasta videos. One more plain pasta video is too close, you've seen it. A welding tutorial is too far. Pasta made in a way you haven't seen yet is a small step, and that's the one you stay for. The second half of the guess is that the step that works for you changes as you watch more.

I started it for the fal × 36 Labs hack. I didn't end up going, so it's now an open study.

## Where it's at

Nothing is tested yet. So far there's a hypothesis, a read of the papers and a plan.

| What | State |
| --- | --- |
| The hypothesis and what would prove it wrong | Written: [`docs/framework.md`](docs/framework.md) |
| What the papers say, for and against | Written: [`docs/evidence.md`](docs/evidence.md) |
| Code that scores a video against a viewer's history (`harness/taste.py`, `harness/embed.py`) | Built and unit-tested. Never checked against real people |
| First test, on 1.19 million randomly shown videos (KuaiRand) | Development run done on 1,000 viewers, exploratory only: [`docs/results/kuairand-dev.md`](docs/results/kuairand-dev.md). The confirmatory run on the other 26,285 viewers has not started |
| Human experiment (Feed Accent: two age groups watch the same food videos in a test feed) | Protocol and preregistration drafted in [`docs/study/`](docs/study/). Not run |
| Daily collection of public TikTok counts (`harness/corpus/`) | Running |

This repo used to be a content generator (planner, model gateway, critic panel, decision trace). I took that out in December 2026. The last version with it is commit `e5d63c8`.

## The four claims

### 1. The best step moves (H2, the main one)

How big a step works depends on how much you've already seen around that video.

The papers are mixed. No formal model of taste has a fixed best step. A ranker built on a moving one raised click-through by 2.75 points on 516,201 users (preprint), but that shows the ranker works, which is a different thing from showing the shape of the curve. The one direct lab test found no move (p = 0.38). The papers also disagree on direction: one survey says the step shrinks as you see more, and two typicality studies say it grows.

The test: does staying peak at a different step for viewers with low and high nearby exposure?

### 2. The step is personal (H1)

The same video is a small step for me and a big one for you.

Supported in direction. Nobody has tested it with embeddings on randomly shown videos.

The test: does a viewer's own history predict what they stay for better than someone else's history does?

### 3. Repeats wear out (H5)

The more a video looks like what you just watched, the sooner you swipe.

This is the strongest of the four in the papers, but it has only been measured with category tags, on videos a recommender chose. Watch ratio falls from about 0.75 to 0.60 as same-category videos pile up within an hour.

The test: does looking like the last 5 videos you saw lower staying?

### 4. The scores add something (H7)

No paper tests this directly.

The test: do the scores predict better than a simple model trained on the same embedding with no history?

### What reading the papers changed

- I used to claim one fixed sweet spot per audience. Across 20 studies the shape splits four ways, and the one study that used this repo's formula found a straight line down. The fixed sweet spot is now the rival that claim 1 gets tested against.
- Returning novelty (old things feeling fresh when they come back) is parked. People do go back to media from their youth, but the effect tracks how old they were at the time. What the content looks like was the weakest signal.

## How it's measured

A frozen model turns each video into a list of numbers (an embedding). Two videos are close when their numbers point the same way (cosine similarity). For one viewer and one video, everything is measured against the videos that viewer was shown before:

- **Step** is how far the video is from the average of their history: 1 − cosine to the mean. `taste.novelty()`.
- **Nearby exposure** is how much they've seen close to it: the mean cosine to the 5 nearest videos in the history. `taste.familiarity()`.
- **Recent similarity** is how much it looks like the last 5 videos in the session. Not built yet.
- **Staying** is watching for at least 3 seconds. **Watch ratio** is time watched divided by video length.

No LLM produces these numbers. They come from embeddings and numpy.

Two weak spots I already know about:

- Step and nearby exposure both measure how crowded the history is around the video. If they turn out too correlated in the data, claim 1 can't be tested with them. The first test checks this at Gate 1.
- Embedding distance is a weak stand-in for what people find typical: ρ = 0.015 to 0.265 against human ratings in one 2024 preprint.

## The first test

[KuaiRand](https://kuairand.com/) is the only public short-video log I found where some videos were shown at random: 1,186,059 of them, across 27,285 Kuaishou users. Random matters because a recommender has already picked what you'll like. Same users, same videos: the mean watch ratio is 0.336 when the recommender picked the video and 0.133 when it was random.

In the order it runs:

1. Make every choice on the 1,000-viewer version of the data (4.3 GB, fits on a laptop).
2. Check the gates there: captions cover the histories, the two scores can be told apart, the step range is covered, shuffled embeddings give nothing, and the sample is big enough to find a shift.
3. Freeze the code, the model and the score file. Post the file's hash.
4. Join the scores to watch time for everyone else, once. This needs the full data: about 50 GB of disk and caption embeddings for up to 32 million videos.
5. Report whichever of the seven outcomes in the framework it lands on.

The biggest limit: KuaiRand has captions and no video frames. A result here is about topic and wording, and says nothing about looks or sound.

## Run it

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'

HARNESS_FAKE=1 .venv/bin/pytest            # fast tests, no network
HARNESS_FAKE=1 .venv/bin/pytest -m slow    # downloads CLIP, DreamSim, DINOv2
```

## The TikTok collector

`harness/corpus/` collects public TikTok video counts for the human study, once a day, through Monid (a scraping API, free tier only). It tracks views and likes against each creator's own median. That is reach. Whether people stayed to watch is a separate question the counts can't answer. The data stays on my machine. [`corpus/README.md`](corpus/README.md) has the commands, and [`PRIVACY.md`](PRIVACY.md) covers what is kept and how to opt out.

## Read next

1. [`docs/framework.md`](docs/framework.md): the definitions, the claims, the first test and its limits.
2. [`docs/evidence.md`](docs/evidence.md): each claim against the published work, with what was read in full and what only as an abstract.
3. [`docs/research.md`](docs/research.md): my earlier background reading on familiarity, novelty and returning novelty.
4. [`docs/study/`](docs/study/): the Feed Accent protocol, preregistration draft, consent text and analysis scripts.

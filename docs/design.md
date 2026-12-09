# Creative Harness: System Design

Source: https://claude.ai/artifact/GSJ1PH9tP9URENGeoqaqAJ (this file is a local copy, Nov 28 2026). Research behind every choice: `docs/research.md`.

## Intent and why

The harness takes a brief and an ICP and returns one finished piece of content plus a full, readable record of every creative decision behind it. Each decision is scored against what that audience has already seen.

**The thesis it tests:** taste is accumulated exposure. People like what is familiar up to a peak; what grabs them is a small, acceptable step away from it; and much of what feels new is something they met years earlier. The harness turns that into three measured scores (familiarity, novelty, returning novelty) and aims for the sweet spot between them, not the maximum of any.

**Why it is built this way:** 36 Labs frames creativity as a tree of decisions and says models are bad at navigating it and explaining why. So the tree and its reasons are the product, the content is the proof, and the evals show it beats a plain prompt.

**Who it serves (updated Dec 2026):** this is now a non-commercial research project: an open study of what holds human attention in short video (see `docs/study/`). Its first audience is anyone who wants to check or reuse the method, which is why the reasoning is visible and the results can be checked. The original framing as a hackathon work sample is history, not the purpose.

## Goals, non-goals and anti-goals

**Goals**

1. From a brief + ICP, produce one finished piece in the format the brief needs, plus a decision trace covering every node, option, score and reason.
2. Compute familiarity, novelty and returning novelty from embeddings against the ICP's reference sets, with no LLM in the measuring.
3. Judge candidates with a panel from different model families, comparing pairs in both orders.
4. Show the harness beats a plain prompt to the same generator on the same budget, judged blind by real people.
5. Run end to end in one working day, with cost logged per call.

**Non-goals**

- Publishing to real audiences or learning from live engagement data.
- Training or fine-tuning any model, other than an optional style LoRA via fal's hosted trainer.
- A polished app UI. One static viewer page is enough.
- Long-form video.

**Anti-goals (would make it a failure even if it runs)**

- An LLM producing the taste numbers.
- One judge, or one model family, deciding alone.
- The same model family generating and judging the same thing.
- Hand-editing the final output outside the harness.
- Claiming results the evals don't show.
- A default accent, look or story shape chosen without reference to the ICP.

## Constraints

- **Format unknown:** probably video, but the harness picks it from the brief.
- **Compute:** measuring models run on the laptop (Apple Silicon Mac, use `mps`); heavy scorers (HPSv3, VideoReward, engagement predictor) need one rented GPU or fal Serverless, which needs approval.
- **Keys:** one fal key (`FAL_KEY`) covers generators, LLMs and vision models (via OpenRouter on fal).
- **Reference media:** the ICP's "see now" and "grew up on" sets must be real media this audience has seen, not generated stand-ins, or the familiarity score measures the generator against itself.
- **Testing:** every external call has a fake mode (`HARNESS_FAKE=1`) so the full pipeline is testable offline.

## Approaches

| Approach | What it is | Trade-off |
| --- | --- | --- |
| A. Pipeline + report | Python pipeline, writes an HTML report at the end | Fastest and safest; reasoning only visible after the run |
| B. Live web app | Full app streaming the tree as it grows | Most impressive; roughly double the build |
| **C. Engine + trace + viewer (chosen)** | Python engine logs every step as structured data; one static page draws the tree, scores, reasons and media | Most of B's "watch it think" effect at A's risk |

## Architecture

```
Intake ─▶ Audience research ─▶ Reference sets
                                     │
Cheap stills ◀─ Divergent ideation ◀─ Planner tree
     │
Taste scorer ─▶ Critic panel ─▶ Select top 2–3
                                     │
Final piece ◀─ Video checks ◀───── Render
                    │  fail: redo only that node (max 2 rounds)
                    └──────────────▶ Render
All stages ─▶ Trace + viewer (every option, score and reason)
```

## Components

| # | Stage | In → Out | Models / tools | Done when |
| --- | --- | --- | --- | --- |
| 1 | Intake | Brief text, ICP, goal/CTA, 10–20 example posts the ICP watches → `brief.json` | LLM (planner family) | ICP confirmed by a person; if missing, the system proposed one and it was accepted |
| 2 | Audience research | `brief.json` → `audience.json` (creators, sounds, formats, accent, eras) + `refs/now/`, `refs/formative/` | LLM + web search; client references, ICP data, scraped public posts | Both reference sets hold ≥ 30 real items |
| 3 | Planner (decision tree) | Brief + audience → `tree.json` with nodes: format, story source + arc, hook stack, visual style, sound, shot list | LLM family A | Every node has 3–5 options, each with a reason |
| 4 | Divergent ideation | Tree → concept list | LLM families A, B, C; regenerate in context | Vendi score over concept embeddings above a set floor; near-duplicates dropped |
| 5 | Cheap exploration | Concepts → one still each (optionally at 2–3 LoRA scales) | Fast FLUX on fal; FLUX LoRA trainer + endpoint | Every surviving concept has a still |
| 6 | Taste scorer | Stills + reference sets → familiarity, novelty, returning novelty, band fit | DreamSim, DINOv2, CLIP; numpy | Scores computed for all; calibrated against held-out refs (Eval 1) |
| 7 | Critic panel | Pairs of candidates → rankings + written reasons + failure flags | 3 vision models from different families (not family A) via OpenRouter on fal; HPSv3 if GPU | Every pair judged in both orders; flips logged as ties |
| 8 | Select | Scores + rankings → top 2–3 branches | Bradley–Terry + band fit + quality gates | Selection rule fixed before the run |
| 9 | Render | Top branches → video, music or voice, assembled cut | Best video model on fal on the day; music/voice model; ffmpeg; beat tracking | A complete piece per branch |
| 10 | Video checks | Rendered pieces → hook-stack, sync and craft scores | Optical flow + cut detection (first second), audio onset, beat alignment, DeepGaze on frame 1, VideoReward if GPU, panel via video understanding | All checks logged; failures point to the node responsible |
| 11 | Targeted revision | Failed node → regenerated node → back to 9 | Same as the failing node's stage | At most 2 rounds; best version kept, not last |
| 12 | Trace + viewer | All logs → `trace.json` → `viewer.html` | Static HTML/JS | Every kept or cut branch shows its reason and scores |

**Hook stack (stage 10):** text hook is an open question but concrete; visual hook has motion *starting* in the first second; audio hook lands in the first second; cuts land on beats; accent matches the ICP's reference media; script built on a borrowed human story and one of the six arcs.

## Taste scores

All three scores use the same embeddings against two reference sets: **N** ("what they see now") and **F** ("what they grew up on"). Each is computed with DreamSim (look) and CLIP (meaning) and reported separately. sim = cosine similarity; topk = mean of the k most similar items, k = 5.

- familiarity(x) = topk over n in N of sim(x, n)
- novelty(x) = 1 − sim(x, mean(N))
- returning(x) = topk over f in F of sim(x, f) − topk over n in N of sim(x, n)

**Sweet spot (band fit):** every block follows an inverted U but the research gives no reusable peak, so the band is set from data:

1. Hold out 20% of N. Compute novelty for held-out items ("typical") and for 50 off-topic images ("far").
2. Band = [75th percentile of typical, 25th percentile of far].
3. Band fit = 1 inside the band, falling linearly to 0 one band-width outside.
4. If a human ranking runs (Eval 2), shift the band toward what people preferred and log the shift.

Returning novelty is a tie-breaker among candidates inside the band, not a gate.

## Data contracts

Field names are fixed; add fields, never rename.

**brief.json**

```json
{
  "brief": "text as given",
  "goal": "what the viewer should do",
  "icp": {"age_range": "18-24", "region": "UK", "platforms": ["tiktok"], "interests": [], "confirmed_by": "person"},
  "examples": ["path or url"],
  "constraints": {"max_seconds": null, "must_include": [], "budget_usd": 0}
}
```

**audience.json**

```json
{
  "creators": [], "sounds": [], "formats": [],
  "accent": "taken from reference media",
  "eras": {"teen_years": [2014, 2019], "home_era": [1998, 2006]},
  "refs": {"now": "refs/now/", "formative": "refs/formative/"}
}
```

**Decision-tree node (tree.json holds a list of these)**

```json
{
  "id": "hook.text",
  "parent": "concept.3",
  "question": "What is the opening line?",
  "options": [
    {"id": "a", "value": "...", "reason": "why this option", "by": "model id",
     "scores": {"familiarity": 0.0, "novelty": 0.0, "returning": 0.0, "band_fit": 0.0, "panel_bt": 0.0},
     "status": "kept | cut | revised", "status_reason": "..."}
  ],
  "chosen": "a"
}
```

**Trace event (trace.json is an append-only list)**

```json
{"t": "ISO time", "stage": 7, "node": "hook.text", "action": "compare",
 "model": "endpoint id", "input": "paths", "output": "paths or values",
 "cost_usd": 0.0, "note": "plain-language reason"}
```

## Evals

| # | Required? | Question | How | Pass |
| --- | --- | --- | --- | --- |
| 1 | Yes | Do the taste scores measure what we think? | Held-out ICP refs vs 50 off-topic images | Held-out refs score clearly more familiar |
| 3 | Yes | Is the critic panel order-stable? | Every comparison in both orders | Flip rate reported; flips become ties |
| 4 | Yes (headline) | Does the harness beat a plain prompt? | Same brief, generator and budget: one-shot prompt vs harness; people vote blind | Harness wins clearly; result reported either way |
| 7 | Yes | Can every choice be explained? | Script checks every kept/cut option has a reason and scores | 100% coverage |
| 2 | If time | Does the panel agree with people? | 20 candidate pairs ranked by 3–5 people and by the panel | Panel beats any single judge |
| 5 | If time | Does each part earn its place? | Rerun without taste scores, then without the critic | Each removal loses |
| 6 | If time | Does it generalise? | Second brief, no retuning | No collapse |

With only a handful of voters, Eval 4 can show a large win but not a small one; the write-up says so.

## Hosting and budget

- **Tier 1 (laptop):** DreamSim, DINOv2, CLIP, Vendi, DeepGaze, Audiobox Aesthetics, MERT, taste maths.
- **Tier 2 (one rented GPU, only after Tier 1 works):** HPSv3, then VideoReward if output is video, behind a small web service.
- **Tier 3 (stretch):** engagement predictor (LMM-EVQA), diffusion familiarity score.
- **Budget:** hard cap in `brief.json`; every call logs its cost; the pipeline stops before the cap. Video renders limited to the top 2–3 branches plus the baseline.

## Decisions

**Decided by the owner**

- Input = brief + ICP; no ICP means propose one and confirm.
- Research the ICP's tastes before generating.
- Familiarity, novelty and returning novelty as the core taste measures.
- Hook stack (text, visual, audio), motion from the first frame, sound designed to the beat, borrowed and logical story.
- Laptop for measuring models.
- Reference media: client references and ICP data, plus scraping of public posts. Scraped media stays local, used only for measuring, never republished.
- Eval 4 voters: real people (e.g. judges or 36 Labs), voting blind.

**Builder defaults (changeable)**

- Approach C.
- k = 5; band from held-out percentiles; linear fall-off; returning novelty as tie-breaker.
- Panel of 3 vision models from different families than the planner (VAB top three if available on OpenRouter via fal: Claude Sonnet 4.6, Doubao Seed 2.0 Pro, Gemini 3.1 Pro); pairwise, both orders; Bradley–Terry.
- Selection: drop flagged; rank by 0.5 × band fit + 0.5 × normalised Bradley–Terry; returning novelty breaks ties.
- Video taste scores on frames at 0 s, 1 s and midpoint; first frame reported separately.
- Baseline: same brief and ICP text, one LLM-written prompt, same generator and budget; no research, tree or scoring.
- Off-topic images for Eval 1: random sample from a public image dataset.
- Borrowed stories: public-domain tales, myths and well-known tropes only.
- Still/carousel format: render = upscaling; checks = text hook + DeepGaze per frame.
- Max 2 revision rounds; keep best, not last.

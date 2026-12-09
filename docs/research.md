# Taste & Attention: Research for a Creative Harness

Nov 27, 2026 · @captain aru

## Why this research, and how it is organised

Taste has three working parts, familiarity, novelty and returning novelty, and each one has a human mechanism and a machine stand-in for that mechanism. This doc collects the research on both sides before anything gets designed.

The working thesis: taste is built by accumulated exposure. What feels fresh is often an echo of something seen years earlier, so taste moves in cycles.

Why it matters for this challenge: 36 Labs is [an applied AI research firm](https://freehire.me/jobs/harness-research-engineer-36labs-hirehire-ir3brjds) that sees a creative process as a tree of decisions, and says LLMs are poor at navigating that tree and at explaining why a choice was made. Their harness sits over frontier video models, runs from ideation to distribution, and learns from real audience results. Their clients are mainly music labels.

Each block below has three parts: **how it works in people**, **how the machine side measures it**, and **what is still open**. A final section connects the blocks end to end.

## Block 1 — Familiarity

Familiarity raises liking, but only up to a point: past a peak, more exposure lowers it. And what counts is exposure *relative to what else the audience sees*, not a raw count.

### How it works in people

- **Mere exposure is real but not linear.** A [2017 Psychological Bulletin meta-analysis](https://researchportal.murdoch.edu.au/esploro/outputs/journalArticle/A-re-examination-of-the-mere-exposure/991005635870307891) of 268 curves from 81 articles (Montoya et al.) found an inverted-U: liking rises with repetition, then falls with over-exposure. The authors say existing models don't fully explain it.
- **It is relative, not absolute.** [Mrkva & Van Boven](https://par.nsf.gov/servlets/purl/10198302) argue exposure works mainly by making a stimulus stand out against competing stimuli around it. So familiarity has to be measured against an audience's whole feed.
- **The mechanism is ease of processing.** [Reber, Schwarz & Winkielman (2004)](https://pages.ucsd.edu/~pwinkielman/reber-schwarz-winkielman-beauty-PSPR-2004.pdf) propose that the more fluently an object is processed, the more it is liked. Repetition, symmetry, contrast, clarity and prototypicality all work through fluency.
- **Averages look good because they are easy.** [Winkielman et al. (2006)](https://pages.ucsd.edu/~pwinkiel/abs_prototypes.htm) showed prototypical patterns are categorised faster, and that speed mediates their attractiveness.
- **Your "artificial" familiarity is consistent with this.** Fluency can be manufactured (priming, repetition). Nothing in the mechanism requires the familiar thing to be good.

### How the machine side measures it

- **Typicality as distance from a reference set.** [Askin & Mauskapf (2017)](https://knowledge.insead.edu/strategy/what-makes-a-number-one-hit-7186) scored \~27,000 Billboard Hot 100 songs by comparing each song's acoustic features to all charting songs of the *previous year*. Highly typical songs did worse; songs a little different did best ("optimal differentiation").
- **The same idea on images, tested on people.** [Minegishi & Shimojo (2026)](https://library.imaging.org/jpi/articles/9/0/000401) averaged neural features (EfficientNet-B0) of 30 web images into a "standard vector" and used 1 − cosine similarity as distance from typical. With 22 raters, an inverted-U model fit moderately (R² 0.55–0.61). Clarity was the strongest predictor of liking (R = 0.93).
- **Prototype = mean embedding.** Cognitive-science work on deep models [computes typicality](https://arxiv.org/html/2405.16128v1) as cosine similarity between an item's vector and the category's mean vector. CLIP embeddings are the common choice because they [place images with similar style and subject close together](https://arxiv.org/pdf/2504.08446).

### What is still open

- Which reference set stands in for "what this audience has seen": the brief's examples, trending posts, or a category scrape? Askin used a one-year window; the right window for TikTok is unknown.
- Where the over-exposure peak sits for a given category, and whether embedding distance tracks it.
- Embedding distance mixes layout, colour and subject ([a limitation Minegishi names](https://library.imaging.org/jpi/articles/9/0/000401)). Familiarity may need separate measures per dimension.
- Clarity dominated in an informational context. Its weight in entertainment content is untested.

## Block 2 — Novelty

Novelty draws attention, but liking for it also follows an inverted-U, and novelty only exists relative to an observer's expectations. Models are structurally bad at producing it.

### How it works in people

- **The Wundt curve.** In Berlyne's model, [novelty, complexity, uncertainty and conflict](https://pmc.ncbi.nlm.nih.gov/articles/PMC5095118) carry the most "arousal potential". [Very low and very high arousal potential give low pleasure; moderate levels give the most](https://frontiersin.org/articles/10.3389/fnhum.2016.00536/full).
- **It still holds up, mostly.** A [review of 57 music-preference studies over 115 years](https://researchers.westernsydney.edu.au/en/publications/back-to-the-inverted-u-for-music-preference-a-review-of-the-liter/) (Chmiel & Schubert) found only two fully incompatible with the inverted-U. The arousal explanation is contested; the curve itself explains a lot of data.
- **Complexity is not one thing.** A [study of 206 participants](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2016.00536/pdf) found complexity and arousal tightly linked (r > 0.85). Controlling for familiarity, complexity vs. beauty was an inverted-U. Familiarity is a confound you must control for.
- **Surprise, defined precisely.** [Itti & Baldi](https://ilab.usc.edu/publications/Itti_Baldi09vr.html) define surprise as the gap between an observer's beliefs before and after seeing something. Only data that moves beliefs counts, however rare it is. Surprise is observer-specific: the same clip surprises different people differently.
- **Surprise predicts where eyes go.** In their [video eye-tracking work](https://ilab.usc.edu/publications/Itti_Baldi05imsc.html), 72% of gaze shifts went to locations more surprising than average, rising to 84% where four viewers agreed. Surprise [beat five other metrics on over 45,000 frames](https://ilab.usc.edu/publications/Itti_Baldi06cvnms.html) of TV and games.

### How the machine side measures it

- **Surprise from a model of the viewer.** Bayesian surprise needs a prior: a model of what the audience expects. Within a sequence, [surprise decreases like the inverse of the number of examples seen](https://pmc.ncbi.nlm.nih.gov/articles/PMC2860069), which is habituation in maths.
- **Novelty as free energy.** [Yanagisawa et al.](https://astro.paperswithcode.com/paper/information-theoretic-free-energy-as-emotion) model arousal potential as "sensory surprisal" = information gain from novelty + information from complexity, then apply the Wundt curve to it. This is the most direct formula linking the two blocks.
- **Novelty as distance in embedding space.** Image-generation research measures novelty as [distance from a category's typical images in CLIP space](https://arxiv.org/pdf/2510.10715), with spread across outputs measured by Vendi score.
- **Models resist novelty.** [NoveltyBench](https://arxiv.org/abs/2504.05228) (CMU, COLM 2025) tested 20 leading models and found all [generate significantly less diversity than human writers](https://arxiv.org/html/2504.05228). [Larger models in a family were often less diverse](https://arxiv.org/html/2504.05228v4). It counts distinct ideas among k samples.
- **Ideas cluster across models too.** [IDEAFix (2026)](https://arxiv.org/pdf/2606.00875) found an "LLM hivemind": prompting raises the novelty of individual ideas, but models still converge on similar solutions.
- **Self-critique can flatten.** [LLM Review (2026)](https://arxiv.org/abs/2601.08003) found multi-agent feedback can homogenise creative output. Their fix, blind peer review, has agents exchange feedback but revise independently.

### What is still open

- Surprise needs a prior. What is the cheapest credible prior for "this audience": the same reference set as Block 1, or something else?
- Is novelty one axis (distance from the centre) or several (subject, style, structure, sound)? A clip can be novel in one and familiar in the others; Askin's hits differed on a few features only.
- How far a generator can be pushed off its default modes before quality breaks.

## Block 3 — Returning novelty

The cycle has a mechanism: habituation wears novelty down, so creators must keep raising arousal potential, and the cheapest source is old material the current audience hasn't been saturated with. Memory research pins down which old material: what people met in their teens, and what played at home when they were small.

### How it works in people

- **Habituation drives style change.** Martindale's [theory of aesthetic evolution](https://sites.ualberta.ca/~dmiall/Computing/Readings/Martindale_1986.pdf) holds that artists must keep producing novel work to counter audience boredom. This pushes novelty, unpredictability and complexity steadily up, while content oscillates within and across styles.
- **Rate matters.** In Martindale's account, [arousal potential must rise at the rate the audience wants](https://profile.google.com/krwlomtm): too slow and they get bored, too fast and they don't follow. Artists also take the path of least effort, which favours recycling.
- **What sticks from youth.** Music-memory research finds a [reminiscence bump peaking around age 14](https://dro.dur.ac.uk/32107) for chart songs from that period. A [2025 study of nearly 2,000 people in 84 countries](https://www.jyu.fi/en/news/global-study-shows-why-the-songs-from-our-teens-leave-a-lasting-mark-on-us) found the peak near 16 for men and after 19 for women. It [holds across age groups, countries and genres](https://pmc.ncbi.nlm.nih.gov/articles/PMC10357890).
- **Your "age 5 or 10" point is in the data.** [Krumhansl & Zupnick (2013)](https://www.psychologicalscience.org/journals/psychological-science/0956797613486486/) found young adults' recognition, preference and emotional response also peaked for their *parents'* generation of music, likely because it played at home in childhood. They call this "cascading reminiscence bumps".
- **The cycle can be measured.** Zajdela, Abrams et al. at Northwestern measured hemlines, waistlines and necklines across [about 37,000 images over 150 years](https://www.sciencefocus.com/news/major-fashion-rule-mathematically-true-20-years). They found a roughly 20-year cycle, [modelled as tension between conforming and standing out](https://www.mccormick.northwestern.edu/news/articles/2026/03/bell-bottoms-today-miniskirts-tomorrow/). [Since the 1980s the patterns are less clear](https://www.bluewin.ch/en/news/mini-skirts-every-20-years-researchers-calculate-the-fashion-cycle-li.3149832) as styles fragment.
- **The loop is speeding up online.** Culture writers report the [nostalgia loop getting smaller and faster](https://www.npr.org/2022/03/01/1081115609/from-tumblrcore-to-2014core-the-nostalgia-loop-is-getting-smaller-and-faster) ("2014core"). This is journalism, not measurement.
- **Nostalgia for eras never lived.** Gen Z responds to ["vicarious nostalgia"](https://www.forbes5.pitt.edu/article/nostalgia-generation) for decades they didn't experience. But a [2026 survey of 500 people](https://www.emerald.com/books/chapter-pdf/11511821/978-1-83708-230-820261021en.pdf) found only 39% of Gen Z reported a strong emotional reaction to nostalgia marketing, vs 62% of Gen X. Most nostalgia-marketing evidence is small surveys and student theses.

### How the machine side measures it

- **Martindale made computable.** [Creative Adversarial Networks](https://arxiv.org/abs/1706.07068) (Elgammal et al., 2017) built Martindale's theory into a generator: [maximise deviation from established styles while staying within the art distribution](https://arxiv.org/abs/1706.07068v1). It raises arousal potential via [style ambiguity](https://arxiv.org/pdf/1706.07068) without leaving "acceptable".
- **Cycles as a dynamic system.** The Northwestern work models fashion as conformity vs. differentiation over a feature time series. The same method could run on embeddings of dated content.
- **A candidate measure (proposal, not from a paper):** returning novelty = similarity to the audience's *formative-years* reference set (teens and childhood-home era) minus similarity to their *current* feed. Each ingredient is sourced above; the combination is untested.

### What is still open

- The cycle period for short-form video, as opposed to dresses. If loops are speeding up, the "formative" window may be years, not decades.
- Whether vicarious nostalgia (eras never lived) works through the same mechanism as personal nostalgia, or is just familiarity from re-circulated content.
- No paper found yet that measures returning novelty directly on social video. This is the biggest research gap, and possibly the most original part of your thesis.

## Block 4 — Attention in short-form video

On swipe feeds the decision happens in the first seconds, and the same inverted-U shows up again: moderate sensation beats maximum sensation for likes and shares. Content features add real but modest predictive power on top of follower count.

- **Swipes cluster at the start and the end.** In a TikTok-style study, [users were most likely to swipe soon after playback began or at the end](https://arxiv.org/pdf/2204.12954) (Dashlet). The middle matters less than the opening.
- **Sensation has an optimum.** A [2026 model of message sensation value](https://arxiv.org/abs/2604.19995), trained on 1,200 rated videos and validated on 14,492 from three platforms, found higher sensation raises sensory engagement, but has an inverted-U with behavioural engagement.
- **Over-used trends hurt; typical profiles help.** In [9,654 brand TikToks](https://arxiv.org/html/2606.16053), trending sounds went with fewer likes and saves, while videos resembling the corpus-typical profile got more likes. Familiarity and over-exposure, both visible in one dataset.
- **Audio is a signal, not decoration.** Audio source type was the only content variable predicting all four outcomes in that study. In the [SnapUGC challenge](https://arxiv.org/abs/2508.02516), the audio-aware model consistently beat the visual-only one.

| Study | Predicts | From | Result |
| --- | --- | --- | --- |
| [Decoding the Hook](https://arxiv.org/html/2602.22299) (Meta, 2026) | Ad cost per result | First 3 s: MLLM-named hook strategy + audio features | R² 0.21–0.66 by vertical; best strategy varies by vertical |
| [Brand TikTok theory annotation](https://arxiv.org/html/2606.16053) (2026) | Likes, comments, shares, saves | 75 LLM-coded features (Gemini 2.5 Pro) | Content adds \~0.06–0.08 R² over follower count + age |
| [Message sensation value](https://arxiv.org/abs/2604.19995) (2026) | Sensory + behavioural engagement | Multimodal features | Inverted-U for behaviour |
| [ViASNet](https://arxiv.org/abs/2605.29302) (2026) | Where and when viewers look | Visual + audio + semantic features | Frame-by-frame saliency for short ads |
| [SnapUGC LMMs](https://arxiv.org/abs/2508.02516) (2025) | Engagement of user videos | Key frames + text ± audio | Audio-aware model wins |

### What is still open

- LLM coding of deeper constructs is unreliable: [68% accuracy vs. humans overall](https://arxiv.org/html/2606.16053), weakest on semiotic and archetypal variables. A critic asked about "narrative arc" may be guessing.
- All of these are associational, and most use platform data a hackathon won't have. Which can run pre-upload on a generated clip?
- [Hook strategies that work differ by vertical](https://arxiv.org/html/2602.22299). Music promo is not covered by any study found.

## Block 5 — Machine judges of taste

Machine judges are the weakest link. Frontier models pick the best and worst image in a set less than half as reliably as experts, and every off-the-shelf aesthetic reward model has a built-in bias a generator will learn to exploit.

### Model-as-critic

- **Big gap to experts.** On the [Visual Aesthetic Benchmark](https://arxiv.org/abs/2605.12684) (2026), 20 frontier multimodal models and six reward models picked both best and worst correctly across three orderings in at most [26.5% of tasks, vs 68.9% for human experts](https://arxiv.org/html/2605.12684v1). Accuracy fell as candidate sets grew.
- **Compare, don't score.** The same paper found [scalar scores align poorly with experts' own direct comparisons](https://arxiv.org/abs/2605.12684), while direct ranking gave much higher agreement. Models also showed positional instability: answers changed with candidate order.
- **Spotting failure is easier than picking the best.** VAB notes [detecting aesthetic failure is in some cases easier than identifying the strongest image](https://bytez.com/docs/arxiv/2605.12684/paper). On UI design, models [can spot the degraded version but rarely say which principle broke and where](https://arxiv.org/pdf/2609.34854) (best 24.7%).

### Reward models

- **Each has a taste of its own.** HPSv2 favours [bright lighting, rich detail and vivid colour; PickScore the opposite](https://arxiv.org/pdf/2509.23082). Under optimisation, [HPSv2 drifts to reddish tones, PickScore to purple, ImageReward to overexposure](https://arxiv.org/html/2509.06942v3).
- **Optimising them breaks images.** In one RL run, [HPSv2 scores kept rising while image quality collapsed into oversaturation around step 160](https://arxiv.org/pdf/2508.20751).
- **They inherit rater bias.** Human-preference reward models [correlate with facial attractiveness edits](https://arxiv.org/pdf/2610.28195) and show [demographic scoring biases and loss of diversity](https://arxiv.org/pdf/2604.13305) under optimisation.

### Personalised taste

- **Taste from a set of images.** [Aesthetic gradients](https://arxiv.org/pdf/2209.12330) steer a CLIP-conditioned diffusion model toward the aesthetic of a user-chosen image set. That is close to your exposure thesis: taste defined by what someone has seen.
- **Taste differs by person.** Personalised aesthetic assessment exists because [different users rate the same image very differently](https://arxiv.org/pdf/2607.15752). Recent models predict individual ratings from a few examples, or [learn preferences from interaction history](https://arxiv.org/abs/2508.08220v1).

### What is still open

- Which judge to trust for which question: embeddings for distance, a model for spotting failures, people for the final pick?
- How to stop the generator learning the critic's bias. Using several judges with opposite biases (HPSv2 vs PickScore) is one idea, untested here.
- No benchmark found for judging *video* taste or hook quality the way VAB does for images.

## Block 6 — Judging a video: the hook stack, motion, sound, story

Your judging theory (a text, audio and visual hook; motion from frame one; sound designed beat by beat; a borrowed, logical story) is mostly supported, with three refinements: the curiosity hook must be concrete, motion must *start* rather than just exist, and accent familiarity is relative to the audience.

### Text hook: an open loop, but concrete

- **Curiosity is an information gap.** Loewenstein's theory is [the most influential psychological account](https://arxiv.org/pdf/1806.04212); curiosity intensity [follows an inverted U with uncertainty](https://ar5iv.labs.arxiv.org/html/1806.04212). Across 100,000+ WeChat articles, [information-gap measures helped predict consumption](https://deepblue.lib.umich.edu/items/e4235eeb-79e7-4491-85c9-92425c1fd8d9/full).
- **Pointing to missing information works,** especially with something familiar: curiosity and click intention rose [when copy pointed to missing information and when familiarity was greater](https://digitalcommons.kennesaw.edu/amj/vol13/iss1/7).
- **Vague gaps backfire.** A 2025 field study (Aubin Le Quéré & Matias) built an [automated headline-concreteness scale](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11704130/); in another study, readers' selection on nine newspaper sites [favoured summary headlines](https://api.crossref.org/works/10.1177%2F1461444819863408), and [clickbait gets far fewer shares](https://pmc.ncbi.nlm.nih.gov/articles/PMC8799425).
- **Your example passes:** "5,000 people in the Hunger Games" is a familiar frame (Block 1) with a concrete twist (Block 2) and an open question.

### Visual hook: motion that starts

- **Onset, not motion itself.** [Motion per se does not automatically attract attention; the onset of motion does](https://pubmed.ncbi.nlm.nih.gov/12930472/) (Abrams & Christ 2003). It [captured attention better than motion offset or continuous motion](https://link.springer.com/article/10.3758/APP.72.5.1311). So frame one should show an action beginning or a cut, not a scene that's already been moving.
- **Short, simple scenes hold attention.** Across [2,520 viewings of 42 ads with eye-tracking](https://researchportal.bath.ac.uk/en/publications/the-dynamic-effects-of-visual-complexity-and-scene-cuts-on-viewer/), scene cuts boosted attention, visual complexity hurt it, and short simple scenes raised immersion and ad liking.
- **Chaos grabs but costs.** Chaotic, unorganised edits [catch attention but decrease cognitive processing](https://ddd.uab.cat/pub/uabdivulga/uabdivulga_a2019m2/uabdivulga_a2019m2a4iENG.pdf).

### Process ("oddly satisfying") content: evidence is thin

- As of 2018, [there were no studies on these videos specifically](https://www.livescience.com/62091-oddlysatisfying-videos-satisfying.html). Since then most work is cultural and content analysis: textures and consistencies are [the main components](https://journals.sagepub.com/doi/10.1177/13678779261418682), and the appeal is linked to [symmetry, patterns, repetition, materials and hand movements](https://Www.Wikipedia.org/wiki/Oddly_satisfying_videos).
- A 2026 model for this genre found [visual motion and acoustic dynamics are complementary cues](https://arxiv.org/pdf/2610.28264) for viewer emotion. No controlled study of the "hypnotic" effect was found.

### Sound: on the beat, and the accent the audience knows

- **Beat sync has measurable effects.** A study comparing music videos cut on-beat and off-beat found [cognitive and attentional differences](https://katalog.lib.cas.cz/KNAV/EdsRecord/edb,149872035). Synchronous audio and video [bind into one percept and increase salience](https://core.ac.uk/works/8363526).
- **Accent is familiarity, relative to the listener.** Lev-Ari & Keysar found hard-to-process accents [make speakers sound less credible](https://pure.mpg.de/pubman/item/item_1837436_6/component/file_1837698/LevAriKeysar.pdf), though one replication [failed](https://escholarship.org/content/qt8hd9v4ff/qt8hd9v4ff.pdf). Intelligibility [depends on the talker–listener pairing](https://discovery-pp.ucl.ac.uk/id/eprint/10078794/7/Iverson_Accent%20Intelligibility%20Differences%20in%20Noise%20Across%20Native%20and%20Nonnative%20Accents_AAM.pdf); exposure, including [accents widely heard in the media](https://openaccess.city.ac.uk/id/eprint/3318/1/Cross-accent%20intelligibility%20of%20speech%20in%20noise.pdf), reduces the cost. So the rule is "match the accent this ICP hears most", not a fixed default.

### Story: borrow the structure

- **LLMs add plot holes.** LLM story generation and summarisation [raise plot-hole rates by 100%+ and 50%+ vs human-written originals](https://arxiv.org/html/2504.11900v3); on longer stories models detect plot holes [at close to random](https://arxiv.org/html/2504.11900v1). This supports your idea: start from a human-written story and spin it.
- **There are only a few shapes.** Across 1,327 Project Gutenberg stories, [six core emotional arcs](https://scholarworks.uvm.edu/cemsfac/26) form the building blocks; [some arcs get more downloads](https://arxiv.org/abs/1606.07772v3). The six: [rags to riches, man in a hole, Cinderella, tragedy, Icarus, Oedipus](https://pdodds.w3.uvm.edu/coconuts/docs/2024-2025pocsverse-story-arcs-freeze-dried.pdf).

### How each check could be measured (proposal)

| Check | Measured by |
| --- | --- |
| Text hook is open and concrete | LLM classifier for an open question + a concreteness score; premise familiarity via text embeddings |
| Motion onset in the first second | Optical flow and cut detection on the first frames; DeepGaze on frame one |
| Audio hook in the first second | Onset and loudness detection on the opening audio |
| Sound on the beat | Beat times vs cut and motion-peak times, as an alignment score |
| Accent fits the ICP | Voice chosen from the ICP's reference media, not a default |
| Story is logical | Built on a borrowed human story + one of the six arcs; LLM consistency check on the short script only |

## How the blocks connect end to end

All three taste blocks are measured against the same thing, a model of what this audience has already seen, and all three reward the middle of the range, not the extreme.

&#91;embedded content: end-to-end view · 5 blocks, 2 reference sets, 1 feedback loop\]

The two reference sets at the top are the whole bridge from human to machine: familiarity and novelty are distances from what they see now; returning novelty adds what they grew up on.

### Questions to settle before any design

1. **What stands in for "what this audience has seen"?** Every block depends on it. Candidates: the brief's examples, a scrape of current posts in the category, chart data. Askin used the previous year's charts.
2. **Which embedding, and per which dimension?** One CLIP distance mixes subject, style, colour and layout. Optimal differentiation may mean familiar on most dimensions, new on one or two.
3. **Where is the sweet spot for this category?** Several studies find an inverted-U (Montoya for repeated exposure, the Frontiers 2016 study for complexity, Askin for typicality, Minegishi for distance from typical images), but none gives a peak we can reuse. It may need a quick human calibration (a few people ranking a handful of candidates).
4. **How to define the formative-years set for a given audience?** Reminiscence-bump ages are known; the right content window for short-form video isn't.
5. **What is the critic allowed to decide?** Evidence says: compare candidates rather than score them alone, use it to catch failures, and don't let one reward model's bias become the house style.
6. **Video, not stills.** Most taste evidence is on images and songs. Hook timing and audio need their own measures.

## Building on fal

fal can supply all three roles the harness needs (makers, describers, judges) through one key, with one gap: there is no hosted image-embedding or aesthetic-scoring model in the catalogue, and those are what Blocks 1–3 measure with.

### What fal offers by role

| Role | What's on fal | Examples (endpoint IDs) |
| --- | --- | --- |
| Think and write (concepts, tree, critique) | 200+ LLMs [through one OpenRouter endpoint](https://fal.ai/models/openrouter/router/llms.txt), OpenAI-compatible | `openrouter/router` |
| See (judge stills) | [Any vision-language model](https://fal.ai/models/openrouter/router/vision/api): Claude, GPT, Gemini, Grok, Llama, Qwen, Pixtral; plus open models like [Moondream](https://fal.ai/models/fal-ai/moondream2/object-detection/api) and [Sa2VA](https://fal.ai/models/fal-ai/sa2va/4b/image/api) | `openrouter/router/vision`, `nvidia/nemotron-3-nano-omni/vision` |
| Watch and listen (judge clips) | [Video understanding, audio Q&A, transcription, stem splitting](https://fal.ai/docs/documentation/model-apis/models) | `fal-ai/video-understanding`, `fal-ai/audio-understanding`, `fal-ai/demucs` |
| Make images | [FLUX, Nano Banana, GPT Image and others](https://fal.ai/docs/documentation/model-apis/models) | `fal-ai/flux/schnell` (cheap exploration), `fal-ai/flux-2-pro` |
| Make video | [Kling, Seedance, MiniMax, LTX](https://fal.ai/docs/documentation/model-apis/models); some take audio as input | `fal-ai/kling-video/v3/pro/image-to-video`, `fal-ai/ltx-2.3/audio-to-video` |
| Make sound | [Music (ElevenLabs, MiniMax, Lyria, Stable Audio, YuE), speech, sound effects](https://fal.ai/explore/text-to-music-apis) | `fal-ai/minimax-music/v2.6`, `fal-ai/lyria3` |
| Embed text | [Embeddings via OpenRouter](https://fal.ai/models/openrouter/router/openai/v1/embeddings/api) | `openrouter/router/openai/v1/embeddings` |

fal hosts [1,000+ models and lists them via `GET /v1/models`](https://fal.ai/docs/documentation/model-apis/models), so the harness can choose generators at runtime instead of hard-coding them. Switching between music models is [a one-line endpoint change](https://fal.ai/explore/text-to-music-apis); the same holds across categories.

### The gap: image embeddings and aesthetic scores

- The [model catalogue lists no embedding or scoring models](https://fal.ai/docs/documentation/model-apis/models) besides NSFW filters. CLIP-style image embeddings are the backbone of the familiarity, novelty and returning-novelty measures.
- fal Serverless can host your own model, but [access is approved per account](https://fal.ai/docs/documentation/serverless.md). Request it tonight, or plan to run CLIP on the laptop: embedding a few hundred images is light work.
- The common aesthetic scorer is [a small MLP on CLIP ViT-L/14 embeddings](https://docs.nvidia.com/nemo/curator/0.25.7/curate-images/process-data/classifiers/aesthetic.html) (LAION). It has been [audited for whose taste it encodes](https://arxiv.org/pdf/2601.09896v3) (FAccT '26), so treat it as one biased voice, not ground truth.

### Many judges, weighted differently

Because fal puts many open and closed models behind one key, the critic can be a panel rather than one model. Block 5's evidence says each judge has its own bias (HPSv2 likes vivid, PickScore likes muted), so a panel whose biases cancel is the point. How to weight the panel is covered under Evals below.

## How to build a creative harness

A harness is the runtime around the models, not a prompt. The strongest pattern in the literature is plan, generate, then evaluate with a separate, calibrated critic, keeping a full record of every decision so only the failing part gets redone.

### What a harness is

- A 2026 survey of video-generation agents defines a harness as the [runtime that builds the controller's context, exposes tools, keeps state, routes feedback and enforces budgets and stopping rules](https://arxiv.org/pdf/2610.40191). It treats the harness, not the generator, as the thing to study.
- Its seven parts: [observation, context construction, tools, action execution, memory and state, feedback routing, and admissibility/termination](https://arxiv.org/pdf/2610.40191).
- Harness design moves results a lot: [one team moved a coding agent from top 30 to top 5 by changing only the harness](https://addyosmani.com/blog/agent-harness-engineering/).

### Lessons from Anthropic's taste-driven harness

Anthropic's [harness design post](https://anthropic.com/engineering/harness-design-long-running-apps) is the closest public account of a harness for subjective quality.

- **Three roles.** A [planner expands a short prompt into a spec, a generator builds, an evaluator tests the real output and grades it against hard thresholds](https://anthropic.com/engineering/harness-design-long-running-apps).
- **Taste as criteria.** Four criteria, [design quality, originality, craft, functionality](https://anthropic.com/engineering/harness-design-long-running-apps), weighted toward what the model gets wrong by default. Originality penalised generic "AI slop".
- **Calibration.** [Few-shot examples with detailed score breakdowns](https://anthropic.com/engineering/harness-design-long-running-apps) aligned the evaluator with the author's taste and reduced drift.
- **Never self-grade.** Agents [praise their own mediocre work](https://anthropic.com/engineering/harness-design-long-running-apps); a separate evaluator was far easier to make sceptical.
- **Keep the best, not the last.** Over 5–15 iterations [scores rose then plateaued, and sometimes a middle iteration beat the final one](https://anthropic.com/engineering/harness-design-long-running-apps).
- **Known blind spot.** Because the model can't hear, [musical judgment was weak](https://anthropic.com/engineering/harness-design-long-running-apps). Relevant if the brief involves music: use fal's audio-understanding models as separate ears.

### Closest prior art: brief to ad video

- [AdProducer](https://arxiv.org/html/2611.31466) (Nov 2026) turns a short brief into an ad video: an agent researches with web and image search, writes a timed storyboard, and a frozen video generator renders it.
- Its storyboards follow [an attention-grabbing opening, middle shots that show the selling point, and a memorable close](https://arxiv.org/html/2611.31466).
- Its own stated gaps: [hook quality still trails, and scope is 10-second silent ads](https://arxiv.org/html/2611.31466). Your thesis targets exactly the part it misses: why something grabs attention.
- Other multi-agent ad systems use a critic loop: [BrandFusion](https://arxiv.org/html/2603.02816v1) tests removing its critic agent, and [MAPS](https://arxiv.org/pdf/2610.25748) closes the loop with profile modelling, script, video and feedback-driven refinement.

### Which paper backs which component

Format is a decision in the tree, not a fixed output: the planner picks still, carousel, short or long video, with or without music, from the brief and ICP.

| Component | Job | Rests on |
| --- | --- | --- |
| Intake | Brief + ICP; propose an ICP if missing | MAPS profile modelling; your ICP rule |
| Audience research | Build the "see now" and "grew up on" sets | Askin & Mauskapf (time-windowed reference); reminiscence-bump studies; AdProducer's search step |
| Planner / decision tree | Format, concept, hook, style, sound, each with a reason | 36 Labs' tree of decisions; Anthropic planner; AdProducer storyboard structure |
| Divergent ideation | Many genuinely different ideas | NoveltyBench, IDEAFix (hivemind); LLM Review (revise independently); ideas from different model families |
| Cheap exploration | Stills for every branch | Fast image models on fal |
| Taste scorer (numbers) | Familiarity, novelty, returning novelty, sweet spot | Blocks 1–3: embedding distance, surprise, inverted-U |
| Critic panel (words) | Compare candidates, flag failures | PoLL juries; VAB (compare, don't score); Anthropic calibrated evaluator |
| Targeted revision | Redo only the failing node | Survey: inspectable records, revise affected parts only |
| Final render | Video and sound for the winners | fal video, music and audio models |
| Trace | Every choice, score and reason, kept | Survey provenance; 36 Labs' "explain why" |

## Evals

A bold eval tests three things in order: whether the judges can be trusted, whether each harness part earns its place against a matched baseline, and whether real people prefer the output. Most creative-AI demos only show the third, and only with cherry-picked examples.

### What the research says about judges

- **Juries beat single judges.** [PoLL (Cohere, 2024)](https://arxiv.org/pdf/2404.18796v1) found a panel of smaller models from different families beat a single GPT-4 judge, with less intra-model bias, at [seven to eight times lower cost](https://arxiv.org/pdf/2404.18796). They also found [no single best judge across settings](https://arxiv.org/pdf/2404.18796), and [rankings changed drastically depending on which model judged](https://ar5iv.labs.arxiv.org/html/2404.18796).
- **Known biases.** Judges show [position, verbosity and self-preference bias](https://arxiv.org/html/2506.22316v4). The standard fix for self-preference is a [judge from a different model family than the generator](https://futureagi.com/blog/llm-as-a-judge/). Evidence on position bias is mixed: one 2026 study found it [negligible next to style bias (0.76–0.92)](https://arxiv.org/html/2604.23178v1), but VAB found strong order instability on images. Swap the order anyway; it is cheap.
- **Panels don't fix everything.** Ensembling, agreement reporting and order reversal [address variance within the judge population but not biases shared across it](https://arxiv.org/pdf/2606.09843). That is the case for keeping non-LLM signals (embedding scores, people) in the loop.
- **Video craft has a ready-made judge.** [VideoScore2](https://tiger-ai-lab.github.io/VideoScore2) scores visual quality, text alignment and physical consistency, trained on 27K human-annotated videos. It measures craft, not taste: a floor, not the target.
- **Keep the final judge out of the loop.** AdProducer's headline score used a [separate judge not used in training](https://arxiv.org/html/2611.31466), and backed it with a small human study (15 people, 40 clips). The harness survey says the same: [separate internal critics from external evaluators, and use held-out tasks](https://arxiv.org/pdf/2610.40191).

### What the research says about people

- **Pairwise, aggregated with Bradley–Terry,** is the standard for subjective comparisons. A marketing-creativity benchmark used [678 practising creatives and 11,012 pairwise comparisons](https://arxiv.org/pdf/2509.09702v2) and found models tightly clustered: the best beat the worst only [61% of the time head-to-head](https://arxiv.org/pdf/2509.09702v2).
- **Small samples only detect big effects.** Most real comparisons have [small preference margins that need far more judgments than typically collected](https://arxiv.org/html/2601.09084v1). A hackathon human test can show a large win, not a subtle one.

### Proposed eval plan (proposal, not from a single paper)

| # | Question | How | Bar to beat |
| --- | --- | --- | --- |
| 1 | Do the taste scores measure what we think? | Held-out images from the ICP's own feed should score as familiar; random images should not | Clear separation |
| 2 | Can the critic panel be trusted? | 20 candidate pairs ranked by 3–5 people and by the panel | Panel agrees with the human majority more often than any single judge |
| 3 | Is the critic order-stable? | Run every comparison in both orders | Low flip rate; flips logged as ties |
| 4 | Does the harness beat a plain prompt? | Same brief, same generator, same budget: one-shot prompt vs harness | Harness wins the human pairwise vote clearly |
| 5 | Does each part earn its place? | Remove taste scores, then remove critic, rerun | Each removal loses |
| 6 | Does it generalise? | Tune on one brief, test on the others | No collapse on held-out briefs |
| 7 | Can every choice be explained? | Audit the trace: every kept or cut branch has a reason tied to a score | 100% coverage |

Test 4 is the headline; tests 1–3 are what make it believable.

## Technical stack: which model does which job

The stack splits into three layers: **measure** (deterministic maths on embeddings), **score** (small learned models trained on human data), and **reason** (LLMs). LLMs belong in planning, ideation, explanation and as one juror among several, never as the instrument that produces the numbers.

### Where LLMs fit, and where they don't

- **Good at:** reading the brief and ICP, researching the audience, building the decision tree, writing generator prompts, explaining a choice, comparing two candidates in words.
- **Bad at:** steady numeric scores and fine aesthetic ranking. On VAB the best model got best-and-worst right in [26.5% of tasks vs 68.9% for experts](https://arxiv.org/html/2605.12684v1). Claude [can't hear, so its musical judgment is weak](https://anthropic.com/engineering/harness-design-long-running-apps).
- **Never the same family twice.** If one model family writes the concepts, a different family should judge them, to avoid [self-preference](https://futureagi.com/blog/llm-as-a-judge/).
- **Claude Code's role:** build and run the pipeline, plan, and audit traces. Its taste vote counts as one juror. The familiarity, novelty and returning-novelty numbers come from embeddings, not from any LLM.

### The stack

Every pick below is the leader on a published benchmark that measures agreement with people. "Needs GPU" means it won't run comfortably on a laptop: use fal Serverless or drop it.

| Job | Pick | Evidence it's the best available | Runs on | Caveat |
| --- | --- | --- | --- | --- |
| Does it *look* like their feed? | [DreamSim](https://github.com/ssnl/dreamsim) | [96.2% agreement with human similarity judgments on NIGHTS](https://github.com/ssnl/dreamsim), above OpenCLIP (95.5%), DINO (94.6%) and CLIP (93.9%) alone | Laptop | Trained on synthetic image triplets |
| Compare whole sets (density, spread, coverage) | DINOv2 ViT-L/14 | Across 17 metrics and 9 encoders, [DINOv2-ViT-L/14 gave much richer evaluation](https://proceedings.neurips.cc/paper_files/paper/2023/hash/0bc795afae289ed465a65a3b4b1f4eb7-Abstract-Conference.html) than the usual Inception encoder (Stein et al., NeurIPS 2023) | Laptop | Set-level, not pairwise |
| Does it *mean* the same thing? | CLIP or SigLIP | Standard text-image embedding; semantic by training | Laptop | Weak on visual detail |
| Familiarity, novelty, returning novelty | numpy over the embeddings above | Method from Blocks 1–3 | Laptop | Our proposal, untested |
| Spread of the idea set | [Vendi Score](https://github.com/vertaix/Vendi-Score) | [Effective number of unique items](https://arxiv.org/html/2210.02410v2); standard diversity metric | Laptop | Depends on the embedding used |
| General image preference and quality | [HPSv3](https://github.com/ModelTC/HPSv3) (ICCV 2025) | [76.9% on HPDv3 vs 65.6% PickScore, 65.3% HPSv2, 59.9% LAION aesthetic](https://arxiv.org/html/2508.03789v2) | Needs GPU (Qwen2-VL-7B backbone) | Measures broad preference, not this ICP's taste |
| Where eyes land (stills, first frames) | [DeepGaze IIE](https://github.com/matthias-k/DeepGaze) | [Leap to 93% on MIT1003, then state of the art on MIT/Tübingen](https://bethgelab.org/publication/2021_01_linardos) | Laptop | A 2025 model [beats it on all three benchmark datasets](https://alphaxiv.org/abs/2505.10169); saliency models lose [\~40% when moved to a new dataset](https://arxiv.org/abs/2505.10169v1) |
| Would they keep watching? | [LMM-EVQA](https://github.com/sunwei925/LMM-EVQA.git) | [First place, ICCV 2025 short-video engagement challenge](https://arxiv.org/html/2508.02516v2), trained on [real engagement from 2,000+ users](https://arxiv.org/html/2509.02969v1) | Needs GPU | Trained on Snapchat user videos, not ads |
| Video craft | VideoReward, then VideoScore2 | On IsoVRBench, [VideoReward averaged 73.6 vs VideoScore2 64.8](https://arxiv.org/pdf/2610.17234) | Needs GPU | Quality and physics, not taste |
| Music production quality | [Audiobox Aesthetics](https://github.com/facebookresearch/audiobox-aesthetics) (Meta) | Scores [enjoyment, usefulness, complexity and production quality](https://arxiv.org/pdf/2509.01336); used as the AudioMOS 2025 challenge axes | Laptop | A 2026 study found [model-intrinsic signals beat its axes](https://arxiv.org/pdf/2609.37710) on music preference |
| Sound similarity | MERT or MuQ | [MERT matched ensembles of earlier models on MARBLE](https://www.cs.cmu.edu/%7Emusic/cmp/theses/ruibin_yuan_thesis_2023.pdf); [MERT2 now leads 14 of 15 MARBLE metrics](https://arxiv.org/pdf/2609.33757) | Laptop | One vector mixes melody, rhythm and timbre |
| Taste juror (words) | Top three families on VAB | [Claude Sonnet 4.6 26.5%, Doubao Seed 2.0 Pro 23.5%, Gemini 3.1 Pro 22.3%](https://bakeai.inc/research/blogs/visual-aesthetic-benchmark/); best open model [Qwen 3.5 397B at 17.3%](https://bakeai.inc/research/blogs/visual-aesthetic-benchmark/) | fal (OpenRouter) | All far below experts' 68.9% |
| Watch and listen juror | `fal-ai/video-understanding`, `fal-ai/audio-understanding` | No public benchmark found | fal | Unvalidated |
| Planner and ideation | 2–3 LLM families | [Larger models in a family are often less diverse](https://arxiv.org/html/2504.05228v2) (NoveltyBench) | fal (OpenRouter) | Measure spread with Vendi, don't assume it |
| Audience-styled generator | `fal-ai/flux-lora-fast-training` → `fal-ai/flux-lora` | See diffusion section below | fal | Dial setting needs calibration |

### Should the judge be a diffusion model? Partly yes

- **Diffusion models are density estimators, not just image makers.** [Li et al. (ICCV 2023)](https://ar5iv.labs.arxiv.org/html/2303.16203) showed a text-to-image diffusion model's denoising error can classify images with no extra training. [Graham et al.](https://arxiv.org/pdf/2211.07740) use diffusion reconstruction error to detect out-of-distribution images ([code](https://github.com/marksgraham/ddpm-ood)).
- **That is your exposure thesis in machine form.** A diffusion model fine-tuned on the ICP's reference set is a model of "what this audience has seen". Its reconstruction error on a candidate measures unfamiliarity, close to Itti & Baldi's observer prior.
- **But it measures typicality, not quality.** It says how familiar something looks, not whether it's good. It is also slow (many denoising passes per image) and needs your own GPU: fal's trainer [returns weights, not a scoring endpoint](https://fal.ai/learn/serverless/how-to-deploy-a-lora-as-an-api). Treat diffusion scoring as a stretch goal.
- **The version that works tomorrow: use it on the making side.** Train a style LoRA on the ICP references with fal's trainer, [about $2 for 1,000 steps on FLUX.1 dev](https://fal.ai/learn/devs/how-to-fine-tune-flux-with-the-api), then generate through `fal-ai/flux-lora`, which takes a [LoRA scale on each request](https://fal.ai/learn/serverless/how-to-deploy-a-lora-as-an-api). The scale becomes a familiarity dial: high looks like their feed, low departs from it. The embeddings then measure where each output actually landed.

### What to reproduce vs install

- **Install:** on the laptop, DreamSim, DINOv2, CLIP/SigLIP, Vendi Score, DeepGaze, Audiobox Aesthetics and MERT; on a GPU, HPSv3, LMM-EVQA and VideoReward.
- **Reimplement (each is a few lines):** Askin-style typicality (cosine to a time-windowed reference centroid), Minegishi's "standard vector" distance, PoLL voting, Bradley–Terry aggregation.
- **Stretch:** diffusion reconstruction error as a familiarity score (ddpm-ood approach) on a fal Serverless GPU.

### Generators: what the blind-vote leaderboards say

Generator rankings change monthly and the two main boards disagree, so check them again on the day.

- **Video:** Artificial Analysis puts [Wan 3.0 first (Elo 1175)](https://artificialanalysis.ai/video/leaderboard/text-to-video); Arena puts [Gemini Omni Flash first](https://arena.ai/leaderboard/text-to-video?rankBy=labs). In September, a [MiniMax H3 Max post-trained by fal ranked third](https://benchmarklist.com/benchmarks/artificial_analysis_text_to_video/) on the with-audio board.
- **Image:** Arena (21 Nov) has [GPT-Image-2.6 Sunburst first](https://arena.ai/leaderboard/text-to-image/3d-modeling); Artificial Analysis also has [a GPT Image model first](https://artificialanalysis.ai/text-to-image/arena/leaderboard-text).
- **Music:** As of June 2026, [Lyria 3 Pro led the Artificial Analysis instrumental board (1,118), ahead of MiniMax Music 2.6 (1,055)](https://fal.ai/learn/tools/best-text-to-music-apis-2026); both are on fal.

### Where the evidence is thin

- No benchmark found for judging *video* taste or hook quality the way VAB does for images.
- No benchmark found for fal's video- and audio-understanding endpoints as judges.
- Every "taste" model above learned from general raters. None knows a specific ICP; that is what the reference sets and the LoRA dial are for.

### Hosting plan

Run everything that fits on the laptop there, and rent **one** GPU machine for the weekend for the rest, rather than hosting each model separately.

| Tier | What | Where | Cost |
| --- | --- | --- | --- |
| 1 (core, must work) | DreamSim, DINOv2, CLIP, Vendi, DeepGaze, Audiobox Aesthetics, MERT, the taste maths | Laptop | Free |
| 2 (add if time) | HPSv3, then VideoReward if the output is video | One rented GPU running a small web service the laptop calls | RunPod lists an [A100 80GB from $1.39/hr, L40S 48GB $0.86/hr](https://www.runpod.io/llm-models), [billed by the second](https://runpod.io/product/cloud-gpus) |
| 3 (stretch) | LMM-EVQA engagement predictor, diffusion familiarity score | Same machine | Same |

- **Why one machine:** a 7B model in half precision needs about 14 GB of GPU memory for weights alone (7B × 2 bytes), plus overhead. Two or three of them fit on one 80 GB card.
- **Alternative, pay only while running:** Modal's free plan [includes $30/month of compute](https://modal.com/pricing?trk=public_post-text) and bills per second, with an [A100 40GB at $2.10/hr](https://www.morphllm.com/modal-pricing). Less idle cost, more setup code.
- **On-theme option:** fal Serverless, if fal [approves access for your account](https://fal.ai/docs/documentation/serverless.md). Request it anyway; judges may like it.
- **Don't rely on public demo pages:** at least one public HPSv3 demo on Hugging Face showed a [runtime error](https://huggingface.co/spaces/sdsdgwe/HPSv3/blob/main/hpsv3/__init__.py).

## Sources

Primary papers by block. Each claim above links to the page it came from; pages marked (read) were opened in full, the rest from abstracts and search excerpts.

- **Company:** [36 Labs Harness Research Engineer listing](https://freehire.me/jobs/harness-research-engineer-36labs-hirehire-ir3brjds) (read) · [36labs.ai](https://36labs.ai/)
- **Familiarity:** [Montoya et al. 2017](https://researchportal.murdoch.edu.au/esploro/outputs/journalArticle/A-re-examination-of-the-mere-exposure/991005635870307891) · [Mrkva & Van Boven](https://par.nsf.gov/servlets/purl/10198302) · [Reber, Schwarz & Winkielman 2004](https://pages.ucsd.edu/~pwinkielman/reber-schwarz-winkielman-beauty-PSPR-2004.pdf) · [Winkielman et al. 2006](https://pages.ucsd.edu/~pwinkiel/abs_prototypes.htm) · [Askin & Mauskapf 2017](https://Www.Gwern.net/doc/culture/2017-askin.pdf) · [Minegishi & Shimojo 2026](https://library.imaging.org/jpi/articles/9/0/000401) (read) · [Chen et al., MAYA and category richness](https://pure.cardiffmet.ac.uk/en/publications/categorization-and-aesthetic-preference-examining-typicality-and-/)
- **Novelty:** [Itti & Baldi 2009](https://ilab.usc.edu/publications/Itti_Baldi09vr.html) · [Baldi & Itti 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2860069) · [Chmiel & Schubert review](https://researchers.westernsydney.edu.au/en/publications/back-to-the-inverted-u-for-music-preference-a-review-of-the-liter/) · [Complexity and beauty, Frontiers 2016](https://frontiersin.org/articles/10.3389/fnhum.2016.00536/full) · [NoveltyBench](https://arxiv.org/abs/2504.05228) · [IDEAFix](https://arxiv.org/pdf/2606.00875) · [LLM Review](https://arxiv.org/abs/2601.08003)
- **Returning novelty:** [Martindale 1986](https://sites.ualberta.ca/~dmiall/Computing/Readings/Martindale_1986.pdf) · [Krumhansl & Zupnick 2013](https://www.psychologicalscience.org/journals/psychological-science/0956797613486486/) · [Jakubowski et al. 2020](https://dro.dur.ac.uk/32107) · [Renwick & Woolhouse 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10357890) · [Northwestern fashion cycle 2026](https://news.northwestern.edu/stories/2026/03/bell-bottoms-today-miniskirts-tomorrow-math-reveals-fashions-20-year-cycle) · [CAN, Elgammal et al. 2017](https://arxiv.org/abs/1706.07068)
- **Short-form attention:** [Message sensation value](https://arxiv.org/abs/2604.19995) (read) · [Brand TikTok theory annotation](https://arxiv.org/html/2606.16053) (read) · [Decoding the Hook](https://arxiv.org/html/2602.22299) (read) · [SnapUGC engagement](https://arxiv.org/abs/2508.02516) (read) · [ViASNet](https://arxiv.org/abs/2605.29302) · [Dashlet](https://arxiv.org/pdf/2204.12954)
- **Machine judges:** [Visual Aesthetic Benchmark](https://arxiv.org/abs/2605.12684) · [Reward model biases](https://arxiv.org/pdf/2509.23082) · [Pref-GRPO](https://arxiv.org/pdf/2508.20751) · [Attractive faces skew reward models](https://arxiv.org/pdf/2610.28195) · [Aesthetic gradients](https://arxiv.org/pdf/2209.12330)
- **fal:** [Model catalogue](https://fal.ai/docs/documentation/model-apis/models) (read) · [OpenRouter LLMs on fal](https://fal.ai/models/openrouter/router/llms.txt) · [OpenRouter vision on fal](https://fal.ai/models/openrouter/router/vision/api) · [Music models on fal](https://fal.ai/explore/text-to-music-apis) · [fal Serverless](https://fal.ai/docs/documentation/serverless.md)
- **Harness:** [Anthropic, harness design for long-running apps](https://anthropic.com/engineering/harness-design-long-running-apps) (read) · [Agent harnesses for video generation survey](https://arxiv.org/pdf/2610.40191) (read) · [AdProducer](https://arxiv.org/html/2611.31466) (read) · [BrandFusion](https://arxiv.org/html/2603.02816v1) · [MAPS](https://arxiv.org/pdf/2610.25748)
- **Evals:** [PoLL, Replacing Judges with Juries](https://arxiv.org/abs/2404.18796v2) · [Judging the Judges 2026](https://arxiv.org/html/2604.23178v1) · [Scoring bias in LLM judges](https://arxiv.org/html/2506.22316v4) · [Shared judge bias](https://arxiv.org/pdf/2606.09843) · [VideoScore2](https://arxiv.org/abs/2509.22799) · [Marketing creativity benchmark](https://arxiv.org/html/2509.09702v2) · [How many human judgments are enough?](https://arxiv.org/html/2601.09084v1)
- **Stack:** [Diffusion Classifier](https://arxiv.org/abs/2303.16203v3) · [DDPM for OOD detection](https://arxiv.org/pdf/2211.07740) · [CLIP vs DINOv2 ablation](https://arxiv.org/pdf/2505.24838) · [Vendi Score](https://arxiv.org/html/2210.02410v2) · [Aesthetic Predictor V2.5](https://github.com/discus0434/aesthetic-predictor-v2-5) · [DeepGaze](https://github.com/matthias-k/DeepGaze) · [MERIT, music similarity](https://arxiv.org/html/2605.27346) · [fal FLUX LoRA training](https://fal.ai/learn/devs/how-to-fine-tune-flux-with-the-api) · [Deploy a LoRA on fal](https://fal.ai/learn/serverless/how-to-deploy-a-lora-as-an-api)
- **Model picks:** [DreamSim](https://github.com/ssnl/dreamsim) · [Stein et al. 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/0bc795afae289ed465a65a3b4b1f4eb7-Abstract-Conference.html) · [HPSv3](https://arxiv.org/html/2508.03789v2) (read) · [VAB leaderboard](https://bakeai.inc/research/blogs/visual-aesthetic-benchmark/) (read) · [Modeling Saliency Dataset Bias](https://arxiv.org/abs/2505.10169v2) · [VQualA 2025 engagement challenge](https://arxiv.org/html/2509.02969v1) · [IsoVRBench](https://arxiv.org/pdf/2610.17234) · [Audiobox Aesthetics](https://arxiv.org/html/2502.05139v1) · [MARBLE](https://arxiv.org/abs/2306.10548v3) · [Artificial Analysis video board](https://artificialanalysis.ai/video/leaderboard/text-to-video) · [Arena text-to-video](https://arena.ai/leaderboard/text-to-video?rankBy=labs) · [fal music guide](https://fal.ai/learn/tools/best-text-to-music-apis-2026) (read)

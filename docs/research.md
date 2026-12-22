# Taste & Attention: Research for a Creative Harness

Nov 27, 2026 · @captain aru

> **Note, 21 December 2026.** This is the background reading from November 2026, written when the project was a content generator for the fal × 36 Labs hack. The sections on building and judging were removed with the generator. The current claim is in [`framework.md`](framework.md), and the newer review in [`evidence.md`](evidence.md) replaces this page where they differ. Two items below are corrected there: the 20-year fashion cycle (Zajdela, Abrams et al.) has no paper or preprint behind it, only a talk and press coverage, and Renwick & Woolhouse is a recall survey, not behavioural data.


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

## Block 5 — Judging a video: the hook stack, motion, sound, story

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
5. **Video, not stills.** Most taste evidence is on images and songs. Hook timing and audio need their own measures.

## Sources

Primary papers by block. Each claim above links to the page it came from; pages marked (read) were opened in full, the rest from abstracts and search excerpts.

- **Company:** [36 Labs Harness Research Engineer listing](https://freehire.me/jobs/harness-research-engineer-36labs-hirehire-ir3brjds) (read) · [36labs.ai](https://36labs.ai/)
- **Familiarity:** [Montoya et al. 2017](https://researchportal.murdoch.edu.au/esploro/outputs/journalArticle/A-re-examination-of-the-mere-exposure/991005635870307891) · [Mrkva & Van Boven](https://par.nsf.gov/servlets/purl/10198302) · [Reber, Schwarz & Winkielman 2004](https://pages.ucsd.edu/~pwinkielman/reber-schwarz-winkielman-beauty-PSPR-2004.pdf) · [Winkielman et al. 2006](https://pages.ucsd.edu/~pwinkiel/abs_prototypes.htm) · [Askin & Mauskapf 2017](https://Www.Gwern.net/doc/culture/2017-askin.pdf) · [Minegishi & Shimojo 2026](https://library.imaging.org/jpi/articles/9/0/000401) (read) · [Chen et al., MAYA and category richness](https://pure.cardiffmet.ac.uk/en/publications/categorization-and-aesthetic-preference-examining-typicality-and-/)
- **Novelty:** [Itti & Baldi 2009](https://ilab.usc.edu/publications/Itti_Baldi09vr.html) · [Baldi & Itti 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2860069) · [Chmiel & Schubert review](https://researchers.westernsydney.edu.au/en/publications/back-to-the-inverted-u-for-music-preference-a-review-of-the-liter/) · [Complexity and beauty, Frontiers 2016](https://frontiersin.org/articles/10.3389/fnhum.2016.00536/full) · [NoveltyBench](https://arxiv.org/abs/2504.05228) · [IDEAFix](https://arxiv.org/pdf/2606.00875) · [LLM Review](https://arxiv.org/abs/2601.08003)
- **Returning novelty:** [Martindale 1986](https://sites.ualberta.ca/~dmiall/Computing/Readings/Martindale_1986.pdf) · [Krumhansl & Zupnick 2013](https://www.psychologicalscience.org/journals/psychological-science/0956797613486486/) · [Jakubowski et al. 2020](https://dro.dur.ac.uk/32107) · [Renwick & Woolhouse 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10357890) · [Northwestern fashion cycle 2026](https://news.northwestern.edu/stories/2026/03/bell-bottoms-today-miniskirts-tomorrow-math-reveals-fashions-20-year-cycle) · [CAN, Elgammal et al. 2017](https://arxiv.org/abs/1706.07068)
- **Short-form attention:** [Message sensation value](https://arxiv.org/abs/2604.19995) (read) · [Brand TikTok theory annotation](https://arxiv.org/html/2606.16053) (read) · [Decoding the Hook](https://arxiv.org/html/2602.22299) (read) · [SnapUGC engagement](https://arxiv.org/abs/2508.02516) (read) · [ViASNet](https://arxiv.org/abs/2605.29302) · [Dashlet](https://arxiv.org/pdf/2204.12954)
- **Model picks:** [DreamSim](https://github.com/ssnl/dreamsim) · [Stein et al. 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/0bc795afae289ed465a65a3b4b1f4eb7-Abstract-Conference.html) · [HPSv3](https://arxiv.org/html/2508.03789v2) (read) · [VAB leaderboard](https://bakeai.inc/research/blogs/visual-aesthetic-benchmark/) (read) · [Modeling Saliency Dataset Bias](https://arxiv.org/abs/2505.10169v2) · [VQualA 2025 engagement challenge](https://arxiv.org/html/2509.02969v1) · [IsoVRBench](https://arxiv.org/pdf/2610.17234) · [Audiobox Aesthetics](https://arxiv.org/html/2502.05139v1) · [MARBLE](https://arxiv.org/abs/2306.10548v3) · [Artificial Analysis video board](https://artificialanalysis.ai/video/leaderboard/text-to-video) · [Arena text-to-video](https://arena.ai/leaderboard/text-to-video?rankBy=labs) · [fal music guide](https://fal.ai/learn/tools/best-text-to-music-apis-2026) (read)

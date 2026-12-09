# Feed Accent: wave-1 protocol

Version 0.2, 2026-12-09. Round 2 of the build–critique loop. This version adopts the revised first wave in the round-1 methods critique (kept privately) §7, fixes the problems listed in §2 below, and turns the design into something that can run by the end of January 2027. Companion files: `PREREGISTRATION.md`, `CONSENT.md`, the owner's private decision log, `analysis/simulate_and_fit.py`, `analysis/confirmatory.R`.

Researcher: Aru, an independent researcher in the UK with no institution. The study is non-commercial research, published openly.

---

## The pitch

Every feed has an accent. A 19-year-old's cooking videos don't look like a 48-year-old's: the kitchens differ, so do the dishes, the pace and the people talking to camera. Feed Accent asks whether a video holds you longer when it speaks your feed's accent. First, 50 people paste food videos from their own TikTok feeds, which maps what each age group actually sees. Then 110 people scroll a feed drawn from the same 80 new cooking videos on their phones, played through TikTok's own player, and every swipe is timed. If videos that look like the 18–24 feed keep 18–24-year-olds watching and lose 40–55-year-olds, and the reverse holds too, then what grabs attention depends on what you've already been seeing. If that doesn't happen, the study is built so the null is a real answer: it can say the effect is smaller than a stated size.

---

## 1. One-screen summary

| Part | Wave-1 choice |
| --- | --- |
| Question | Does a video's similarity to an audience's own feed change that audience's first-seconds decision to keep watching, within one topic? |
| Segments | UK food and cooking viewers on TikTok, aged **18–24** (segment A) and **40–55** (segment B) |
| Each segment's feed (N) | Built from 25 members' own pasted feed videos, expanded through those creators' other recent posts to 300–500 items, equal-sized, creator- and time-disjoint from the stimuli |
| Stimuli | 80 TikTok food videos, 10–45 s, posted 4–12 Jan 2027: 40 from each segment's creator sphere, sampled at random within novelty bins |
| Scoring | CLIP ViT-L/14 on letterboxed 1 fps frames, mean-pooled; familiarity standardised within segment; frozen and hashed before anyone watches |
| Validity gate | Held-out N_A vs N_B items separable at AUC ≥ 0.65, or the pair is changed |
| Playback | TikTok's official embed player only. No copies are ever shown. |
| Session | Phone only, portrait, sound on. A fixed 8-minute feed whatever the participant does, about 14 minutes in total, paid £2.10 (£9/h) |
| Checks | 2 instructed double-tap clips placed by elapsed time, a recognition probe (8 thumbnails, 4 seen) |
| Outcome | Stayed past 3 s of buffering-corrected playback (primary); swipe hazard, completion, loops (secondary) |
| Confirmatory | H1b: `viewer × d` in a binomial GLMM with crossed random effects (participant, video), one-sided α = .05. H1a manipulation check. |
| Smallest effect of interest | b = 0.3 log-odds per SD of relative familiarity (about a 7-point gap in the share who stay past 3 s). Nulls are tested with TOST against ±0.3. |
| Secondary | H5: similarity to the previous video (order is randomised, so this is causal) |
| Sample | Pilot 16; main: recruit until 55 analysable per segment (about 122 recruited) or £400 spent |
| Cost | About £496 on Prolific at the corporate rate (§16). ICO fee extra. |
| Dates | Seeding 5 Jan, gate 8 Jan, stimulus freeze 13 Jan, pilot 14–15 Jan, preregistration 19 Jan, main 20–22 Jan, results report 31 Jan |

---

## 2. What changed from the critique, and why

The critique's revised first wave is adopted as the base. Checking it against the numbers turned up the following problems. Each fix is folded into the sections below.

| # | Problem in the critique's wave 1 | Fix in this protocol |
| --- | --- | --- |
| 1 | **"About 50 videos each" in an 8-minute feed is too optimistic.** Real feeds show long dwell (median watch share 82%, 45% watched to the end, in Zannettou et al.), and 10–60 s food videos run about 25–30 s. A simulation with a bimodal dwell model gives a median of **34 videos per person** (IQR 27–43) even with durations capped at 45 s. Power for b = 0.3 at 110 × 36 is 0.64 (min-F′) to 0.85 (by-video), two-sided, against 0.77–0.93 at 50. | Durations restricted to 10–45 s. Power restated for ~34 videos and the one-sided test: about 0.88 for a calibrated GLMM (§12.4). The pilot measures videos per person, and the budget decision in the owner's private decision log says what extra money buys. |
| 2 | **The seeding task can't produce the reference set it asks for.** 20 seeders × 5 links gives at most 100 creators, but the critique also asks for N "from at least 100 creators" *and* creator-disjoint stimuli. Both can't come from the same 100. | 25 seeders per segment × 6 links. Creators are split at random: two thirds feed N, one third supply stimuli. Floor: ≥ 80 creators and ≥ 300 items per N (§4). |
| 3 | **Pools were never defined.** "40 per segment pool" needs a rule for which pool a video belongs to. | A pool is a segment's *creator sphere*: recent posts by creators that segment's seeders pasted, held out of N (§5). H1a then checks that each segment prefers its own sphere, and H1b tests whether the embedding score explains that preference. |
| 4 | **Instructed checks at trial positions fail in a fixed-time feed.** A slow viewer who sees 25 videos never reaches a check placed at trial 30. | Checks are placed by elapsed time: the first card after 150 s and after 330 s (§8.7). |
| 5 | **The budget left things out.** The ICO fee (tier 1, about £52) and the end-of-session link bonus weren't costed, and the post-feed block didn't fit a 14-minute session. | Post-feed block cut to about 2.5 minutes. Link-sharing starts in wave 2. ICO fee listed separately (§16). |
| 6 | **Pasted TikTok share links can identify the sharer.** Share URLs carry tracking parameters tied to the sharing account. | Links are resolved to a bare video ID on arrival and the raw link is discarded (§4.3). |
| 7 | **The TikTok player may set its own cookies.** Under PECR the site that embeds third-party content needs consent for the storage it triggers. | Consent covers the player's storage explicitly. The app itself sets no cookies and uses no persistent storage (§8.1, `CONSENT.md`). |
| 8 | **Christmas.** December feeds are full of seasonal food, and January feeds turn to "healthy" eating. | All seeding and stimulus windows sit in January. Explicitly seasonal videos are screened out of the stimuli (§5.3). |
| 9 | **Sound on a swipe may not reach the player.** A touch on the parent page does not give user activation to a cross-origin iframe, and iOS Safari is strict about it. | A one-day engineering spike on 4 phones decides between three preregistered playback modes before anything is built around it (§8.3). |
| 10 | **"Separate from job-application material" goes further than s29A needs.** The s29A condition is that the research is non-commercial. Citing a published open study is fine. | The analysis copies are never used for client work, products or work samples. The published findings can be cited like any publication (§15.3). |
| 11 | **Familiarity ratings on seen videos are contaminated by having just seen them.** | The convergent-validity block rates stimuli the participant has *not* reached in their feed (§8.8). |
| 12 | **Python's mixed models were assumed adequate as a cross-check.** | Checked by simulation (§12.5): the Python approximations are calibrated against known truth before anyone relies on them. R/lme4 stays primary. |

Two further points the critique raised are kept and sharpened. Creator age × viewer age is a live alternative explanation for H1, so presenter age band is human-coded and enters a preregistered robustness model, and food has many hands-only videos, which gives a face-free sensitivity subset (§12.6). And even within one topic, a feed reflects sub-topic interests as well as exposure, so wave 1 claims *audience-relative familiarity*, not exposure as such (§19).

---

## 3. Segments and recruitment

**Segments.** Both segments are UK residents who use TikTok at least weekly and see food or cooking videos in their feed. Segment A is aged 18–24 and segment B is aged 40–55. One topic holds topic interest roughly constant. The age contrast is large enough that the two feeds should differ, and it sets up returning novelty (H4) for later waves. Food is low-risk content and was already tested in `DATA-ACCESS.md`.

**Prolific filters** (check names on the day): country of residence UK; age 18–24 or 40–55 (two separate studies, one per segment); device: mobile only; social media use includes TikTok; approval rate ≥ 95%; not in any earlier Feed Accent study (seeding, pilot or main), using Prolific's exclusion of previous studies.

**In-study screener.** The first screen asks: "How often do cooking or food videos show up in your TikTok feed?" (Most days / Weekly / Less often / Never). "Less often" and "Never" are screened out through Prolific's in-study screen-out route with the small fixed payment it requires. Check Prolific's current screen-out rules before launch. If screen-outs aren't allowed for this account, drop the screener and use the answer as a covariate.

**Fallback pair.** If the AUC gate fails for 18–24 vs 40–55 (§7), keep the topic and switch the contrast to UK vs US viewers aged 25–40. That requires a new seeding round, so it costs a week.

---

## 4. Building each audience's feed (N)

### 4.1 Seeding task (Mon 5 Jan)

- 25 people per segment, about 5 minutes, paid £0.75 (£9/h). Separate Prolific studies per segment, so the segment label comes from which study link was used.
- The task: "Open TikTok on your phone. Find 6 cooking or food videos that came up in your For You feed in the last 7 days, not ones you searched for. Use Share → Copy link and paste each link here." Six boxes, one link each.
- Guidance on the page: share only public videos; don't share videos of yourself or people you know; skip any video showing children.
- The page validates that each link is a TikTok link. It does not check whether the video is about food. That is screened later and doesn't affect pay.
- No other questions. No free text. The Prolific ID is used only to pay and is never stored next to the links.

### 4.2 From links to creators

1. Resolve each link to a canonical video ID and creator handle. Discard the raw link at once (§4.3).
2. Drop duplicates, non-food videos (screened by eye from the thumbnail and caption) and videos that are no longer public.
3. Let C_A and C_B be the unique creators per segment. Creators in both sets are **shared**. Shared creators stay in both N sets and never supply stimuli.
4. Split each segment's non-shared creators at random (seed 20270105) into **N-creators** (two thirds) and **stimulus creators** (one third).

### 4.3 Privacy handling of pasted links

TikTok share links (short `vm.tiktok.com` links and long links with query strings) can carry parameters tied to the sharing account. The seeding server follows the redirect once, keeps only the numeric video ID and the creator handle, and never writes the raw link to disk or logs. Creator handles are pseudonymised (salted hash) in every stored table once the creator's posts have been fetched. The lookup from hash to handle stays in one access-restricted file, used only to fetch posts and to honour creator deletion requests.

### 4.4 Assembling N

- **Items:** each segment's pasted videos, excluding any by that segment's stimulus creators, plus its N-creators' posts fetched with Monid `/free/tiktok/videos` (logged out, free tier, `maxCost: 0`).
- **Time window:** posted 23 Nov 2026 – 3 Jan 2027 (pasted videos are kept whatever their post date, because the seeder actually saw them).
- **Length:** 5–90 s. N can be longer than the stimuli, because feeds are.
- **Caps:** at most 8 items per creator.
- **Equal size:** N_A and N_B are subsampled at random to the same size, n_N = min(|N_A|, |N_B|, 500).
- **Floor (gate 0):** each N must have ≥ 300 items from ≥ 80 creators. If not, run a top-up seeding round of 10 more people per segment (about £11) before scoring.

Analysis copies are downloaded with `yt-dlp --ignore-config --no-cookies`, logged out, at one video every 5–10 s. Frames are extracted and embedded, then the video files are deleted. This is copying for computational analysis under CDPA s29A. The copies never leave the laptop.

---

## 5. Stimulus sampling

### 5.1 Population

The **stimulus population for pool X** is every TikTok video that:

- was posted by one of segment X's stimulus creators between **4 and 12 Jan 2027**
- is 10–45 s long
- is public and playable in the embed player on 13 Jan
- passes content screening (§5.3).

Candidates are fetched with Monid `/free/tiktok/videos` on 12–13 Jan. Follower counts come from `/free/tiktok/profile`.

**If the population is too small** (fewer than 60 eligible per pool), widen in this preregistered order and stop at the first step that works: (1) durations up to 60 s; (2) posting window extended to 14 Jan; (3) the 10-person top-up seeding round. The window never moves backwards, because that would overlap N.

### 5.2 Sampling

1. Score every eligible candidate (§6).
2. Within each pool, cut own-segment novelty into 5 equal-count bins.
3. Sample 8 videos per bin at random (seed 20270113), with at most 2 videos per creator. That gives 40 per pool and 80 in all.
4. Designate 16 of the 80 (8 per pool, stratified by bin) as **anchor videos**, to be shown again in later waves to measure drift.
5. Draw a separate **lure set** of 20 videos for the recognition probe, from the same window and filters but from creators in neither stimulus set.
6. Two **warm-up videos** (shared creators, not analysed) open every feed.

The 80 stimuli are a random sample from a defined population. This is what licenses treating videos as random effects (Judd, Westfall & Kenny 2012). Hand-picking is not allowed at any step after the screening rules are applied.

### 5.3 Content screening

Exclude, before sampling, anything that:

- apparently features a child or anyone who might be under 18
- is graphic, sexual or shows injury (including knife accidents)
- is about diet, weight loss, body image, medical claims or supplements
- promotes alcohol, gambling, financial products or paid courses
- is political or about a news event
- is explicitly seasonal (Christmas, New Year resolutions, Veganuary)
- is a paid partnership or ad (TikTok's "Paid partnership" or "#ad" label)
- is a slideshow or photo carousel rather than a video.

Screening is done by Aru from the thumbnail, caption and a muted viewing, *before* scores are looked at. A log records every exclusion and its reason.

---

## 6. Embedding and scoring pipeline (frozen before anyone watches)

The harness today embeds still images only, and its CLIP and DINOv2 preprocessing centre-crops a 9:16 frame, discarding about 44% of its height. The study therefore uses its own scoring module, `attention-study/scoring/` (to be built in the week of 14 Dec), which imports the harness's embedders at a pinned commit and adds what is missing. Nothing in `~/Documents/creative-harness` is changed by this protocol.

### 6.1 Primary familiarity measure

| Step | Rule |
| --- | --- |
| Frames | 1 fps over the whole video, from the analysis copy |
| Preprocessing | Letterbox each frame to a square on black (pad, never crop), then resize to 224 × 224 |
| Embedder | CLIP ViT-L/14, OpenAI weights through `open_clip` (`ViT-L-14`, `openai`), on `mps` |
| Pooling | L2-normalise each frame embedding, mean-pool across frames, L2-normalise again |
| Familiarity | fam(x, R) = mean cosine of x to its k = 5 nearest items in a reference set R |
| Standardisation | For each segment, split N by creator: 80% reference, 20% held out. z(x) = (fam(x, R) − mean of held-out fam) / SD of held-out fam. Repeat over 20 random creator splits (seed 20270106) and average z. |
| Relative familiarity | D(x) = z_A(x) − z_B(x). Positive means "more typical of the 18–24 feed". |
| Model predictor | d = D standardised within pool (pool mean 0, SD 1) |
| Novelty (for strata and H2) | 1 − cosine to the normalised centroid of the segment's reference set, standardised the same way |

Because z is defined against held-out items of the same feed, 0 means "as typical as a typical item of this feed". Equal-size N sets and fixed k stop the top-k score from rising just because one N is larger.

### 6.2 Secondary scores (computed, Holm-corrected, never confirmatory)

| Score | How |
| --- | --- |
| Familiarity by look | DreamSim on the same letterboxed frames, same formula |
| Hook familiarity | CLIP on frames 0–3 s only (for H3, exploratory) |
| Same-sound flag | 1 if the video's sound ID (from its metadata) matches any item in that segment's N |
| Text familiarity | Sentence embedding (all-MiniLM-L6-v2) of the caption, same formula |

### 6.3 Covariates per stimulus

Duration; log follower count; views at freeze (sensitivity only); face present and largest face area (detection only, never recognition); on-screen text present (detection only); audio type (speech / music / trending sound, human-coded); presenter's apparent age band (no person or hands only / under 30 / 30–50 / over 50, human-coded by Aru, never inferred by a model); spoken accent (UK / US / other / no speech, human-coded); cut rate and mean motion energy (computed from frames); posting date. A technical-quality (VQA) score is added if one runs on the laptop. Otherwise it waits for a later wave.

### 6.4 Freezing

On 13 Jan, before the pilot:

1. Write `scores/stimuli_wave1.csv` (video ID, pool, anchor flag, every score, every covariate) and `scores/N_A.txt`, `scores/N_B.txt` (video IDs).
2. Record the SHA-256 of each file, the scoring module's git commit, the harness commit it imports, and model checkpoint hashes.
3. Post the hashes in a timestamped OSF note the same day. The files themselves go public with the preregistration.

After freezing, no score is recomputed for the confirmatory analysis, even if a bug is found. A bug fix gives a second, clearly labelled analysis.

---

## 7. Validity gate and checks (Fri 8 Jan and 13 Jan)

| Check | When | Rule |
| --- | --- | --- |
| **Gate 0: size** | 7 Jan | Each N ≥ 300 items from ≥ 80 creators |
| **Gate 1: separability** | 8 Jan | Over the 20 creator splits, the mean AUC of D for telling held-out N_A items from held-out N_B items must be **≥ 0.65**. If it fails, switch the pair (§3) and don't run the study on this one. |
| Pool check (reported) | 13 Jan | Mean D of pool A stimuli minus pool B stimuli, with its CI. Expected positive. Not a gate. |
| Collinearity (reported) | 13 Jan | Correlation of familiarity and novelty within each segment. Expected strongly negative. Reported so readers know they are nearly one variable. |
| Convergent validity | After main | §8.8 |

---

## 8. The feed-lab app

### 8.1 Architecture

- A static single-page web app (plain TypeScript, no framework needed), hosted free on a static host with a UK or EU region.
- One small logging endpoint (a serverless function) that appends JSON events to a database in the UK or EU.
- No third-party analytics, fonts or scripts. **No cookies and no persistent storage** (no `localStorage`). Session state lives in memory. Logs go out in batches and with `navigator.sendBeacon` when the page is hidden.
- The only third-party content is TikTok's embed player (and its thumbnails, fetched through TikTok's official oEmbed endpoint). TikTok receives the participant's IP address and device information and may set its own storage. Participants consent to this before the feed (`CONSENT.md`).
- The Prolific ID arrives in the URL. It is stored only in a separate payment table that maps it to a random participant code. Every behavioural log uses the random code.
- The app is versioned in git. The version that runs the main study is tagged on 18 Jan and its hash goes in the preregistration.

### 8.2 Screen flow

| # | Screen | About |
| --- | --- | --- |
| 1 | Information and consent | 1.5 min |
| 2 | Food-video screener (§3) | 10 s |
| 3 | Device gate (§8.4) | automatic |
| 4 | Sound check (§8.5) | 45 s |
| 5 | Instructions | 30 s |
| 6 | The feed: 2 warm-ups, then stimuli, 2 instructed checks | **8 min fixed** |
| 7 | Recognition probe (§8.7) | 45 s |
| 8 | Familiarity ratings on 8 unseen stimuli (§8.8) | 1 min |
| 9 | Five questions (§8.9) | 45 s |
| 10 | Debrief and completion code | 30 s |
| | **Total** | **about 14 min** |

**Instructions (screen 5), in full:** "You'll see a feed of public cooking and food videos, played by TikTok's own player. Browse the way you normally would. Swipe up whenever you want the next video. The feed runs for 8 minutes whatever you do, and your pay is the same however many videos you watch. Twice during the feed you'll see a short clip asking you to double-tap it. Please do. Keep your sound on and your phone upright."

The cover story is true but partial: the study is about how people browse short videos. The debrief explains the familiarity question in full. There is no deception.

### 8.3 Playback: TikTok's embed player

- Each card is an iframe: `https://www.tiktok.com/player/v1/{video_id}` with `autoplay=1`, `loop=1`, `controls=0`, `progress_bar=0`, `play_button=0`, `volume_control=0`, `fullscreen_button=0`, `timestamp=0`, `music_info=0`, `description=0`, `rel=0`, `native_context_menu=0`, `closed_caption=0`, and `allow="autoplay; fullscreen"` on the iframe. Parameter names are checked against developers.tiktok.com during the spike.
- Control by `postMessage` (`play`, `pause`, `mute`, `unMute`). Events logged: `onPlayerReady`, `onStateChange` (−1 init, 0 ended, 1 playing, 2 paused, 3 buffering), `onCurrentTime`, `onMute`, `onVolumeChange`, `onPlayerError` (including `AUTOPLAY_ERROR` 3002).
- Three players are alive at once (current, next, next-but-one). The next two are loaded muted and paused, so playback starts without a network wait.
- Nothing is drawn over the player except a transparent gesture layer and the heart animation for a double-tap. TikTok's own attribution, if the player shows any, is never hidden.
- The spike also records what the player shows with `description=0` and `music_info=0`: whether the handle, counts or captions appear. Whatever appears is the same for both segments and is reported.

**Engineering spike (week of 14 Dec, 2 iPhones and 2 Android phones, Safari and Chrome).** It answers one question: does sound-on playback start reliably on swipe? The answer picks the playback mode, preregistered before the main study:

| Spike result | Playback mode | Cost to report |
| --- | --- | --- |
| Unmuted autoplay works on iOS and Android | **Mode 1:** swipe starts the next video with sound | None |
| Works on Android only | **Mode 2:** Android only, through the Prolific phone-OS prescreener plus an in-app check | Selection bias: Android users only |
| Fails on both | **Mode 3:** every video starts muted and playing, with a full-screen "tap for sound" overlay; the clock for dwell starts at first playing either way | Ecological cost: one tap per video |

A fourth route is worth one hour of the spike: a single long-lived player iframe that receives each new video by `postMessage`, if TikTok's API allows it, would keep user activation inside one frame.

### 8.4 Phone-only enforcement

- Prolific's device filter is set to mobile only.
- The app gate requires all of: touch support (`navigator.maxTouchPoints > 0` and `(pointer: coarse)`), a portrait viewport, a short side of 500 CSS px or less (this excludes tablets, including iPads that report a desktop browser), and a mobile browser signal (`navigator.userAgentData.mobile` where available, otherwise the user-agent string).
- A device that fails sees "Please open this study on your phone" and a QR code holding the same study link. It cannot go further.
- Stored: device class (phone), OS family (iOS / Android), browser family and viewport size. The full user-agent string is never stored.
- If the phone turns to landscape during the feed, the feed pauses under a "Turn your phone upright" overlay. The event is logged and the trial is excluded.

### 8.5 Sound check

The participant plays a 4-second clip in which a voice says one common word, then types the word. The clip plays as an HTML video element (the same media path the TikTok player uses), never through Web Audio, because the iOS silent switch mutes Web Audio but not video. Two tries are allowed. Failing twice ends the session with Prolific's screen-out payment. During the feed, the player's `onMute` and `onVolumeChange` events are logged, and a question afterwards asks whether the sound stayed on.

### 8.6 The fixed-time feed

- The feed runs for **8 minutes from the first warm-up**, whatever the participant does. It has no visible timer.
- **Order:** each participant gets their own permutation of all 80 stimuli (seeded by their random code). It is built from triplets. Each triplet is randomly either *similar* (videos 2 and 3 are drawn from the 25% of remaining stimuli most similar to the previous video, on the primary CLIP embedding) or *dissimilar* (drawn from the least similar 25%). At every point in the order, the counts from pool A and pool B differ by at most 2, so whoever stops where gets a balanced mix. Participants see as far into the permutation as their swiping takes them, so each person's videos are a random subset.
- **Swipe:** an upward swipe of 60 px or a quick flick moves to the next card. Swiping back down is not possible. Attempts are logged.
- **Tap:** a single tap pauses or resumes, as in the app. A double-tap shows a heart and is logged as a like (exploratory outcome).
- **Loops:** videos loop, as on TikTok. A video that has played for twice its duration advances by itself. The trial is marked `auto_advanced` and its dwell is censored at that point.
- **End:** at 8:00 the feed stops at once. The trial in progress is marked `ended_by_timer`. If every stimulus has been seen before 8:00, the feed ends early and this is logged.

### 8.7 Attention checks and recognition probe

- **Instructed checks:** two 6-second house-made clips with the text "Double-tap this video" on screen, made by Aru and served from the study's own host. Each is inserted as the first card shown after 150 s and after 330 s of feed time. A check is passed by a double-tap while it plays. Participants are told about the checks in the instructions.
- **Recognition probe:** after the feed, 8 thumbnails appear one at a time with the question "Did you see this video in the feed?" (Yes / No). Four are "old", drawn at random from videos this participant watched for at least 3 s (or any they saw, if fewer than 4 qualify). Four are lures from the lure set. Thumbnails come from TikTok's oEmbed endpoint. Chance is 4 of 8.

### 8.8 Familiarity ratings (convergent validity)

Eight thumbnails of stimuli the participant **did not reach** in their feed (4 per pool, at random), each with two 1–7 ratings: "How often do you see videos like this in your feed?" and "How much would you want to watch this one?" If a participant reached every stimulus, items come from the lure set. Prediction: rated familiarity tracks the item's familiarity to the rater's own segment's N more closely than to the other segment's N.

### 8.9 Post-feed questions

1. On a typical day, how much time do you spend on short-video apps? (bands)
2. How often do food or cooking videos appear in your feed? (repeat of the screener, for consistency)
3. Was your sound on for the whole feed? (Yes / Mostly / No)
4. Did anything go wrong? (tick boxes: videos didn't load, sound problems, phone call or notification, other). No free text.
5. Which phone do you use? (iPhone / Android / other), as a check on the device gate.

### 8.10 Logging and dwell

Every event carries the random participant code, trial index, video ID, a monotonic client timestamp (`performance.now()`) and the event type. Per trial the app records: card shown; first `playing`; every buffering start and end; every pause and resume; loop count (from `onCurrentTime` wrapping back to 0); mute and volume events; page hidden and visible; orientation changes; the swipe; and the flags `autoplay_error`, `auto_advanced` and `ended_by_timer`.

**Buffering-corrected dwell** = (swipe time − first `playing` time) − (time in buffering state between them) − (time paused by the participant). The clock starts at first `playing`, never at card shown. The time from card shown to first `playing` is logged as `startup_delay`.

**Primary outcome:** `stay3` = 1 if buffering-corrected dwell ≥ 3.0 s, else 0.

---

## 9. Pilot (Thu 14 – Fri 15 Jan)

- 16 people (8 per segment), run exactly as the main study with the frozen stimuli.
- It estimates: the stay-past-3 s rate, the dwell distribution, **videos per person**, session length, exclusion rates, the share of trials lost to buffering and autoplay errors, and the variance of video intercepts.
- It does **not** set the sample size or the SESOI. With 16 people, effect sizes are badly biased (Albers & Lakens 2018), and the pilot's outcome data on H1 is never looked at.
- Decision rules fixed now: if the median session exceeds 15 minutes, pay rises to keep £9/h and the main-study cap (§10) stays in pounds, so fewer people are recruited. If more than 25% of trials are lost to technical exclusions, fix the cause and re-pilot with 8 people before preregistering.
- Pilot data is excluded from every confirmatory analysis.

---

## 10. Main sample and stopping rule (Wed 20 – Fri 22 Jan)

- **Target:** 55 analysable participants per segment, 110 in all. About 122 recruited, assuming 10% exclusions (the simulation gives 11%).
- **Stopping rule:** recruit in batches of about 20, split across segments and across morning and evening, until 55 per segment pass the exclusions **or £400 has been spent on the main study**, whichever comes first. Only the exclusion variables are computed during collection, by script. No outcome data is looked at until collection ends.
- **Stimulus availability:** a script checks every stimulus each morning. A deleted or private video is removed from the app at once, and its trials up to that point are dropped from the analysis.
- **Pay:** £2.10 for about 14 minutes (£9/h). Excluded participants are still paid unless they plainly did not take part (no trials at all). This follows Prolific's rules on attention checks.

---

## 11. Outcomes

| Outcome | Definition | Role |
| --- | --- | --- |
| `stay3` | Buffering-corrected dwell ≥ 3.0 s | **Primary** |
| Swipe hazard | Discrete-time hazard of swiping in 0.5 s bins over the first 10 s of playback | Secondary (robustness for H1b) |
| Completion | Dwell ÷ duration, capped at 1 | Secondary |
| Loops | Number of full replays before swiping (capped by auto-advance at 2× duration) | Secondary |
| Videos seen | Count in 8 minutes | Exploratory |
| Likes | Double-taps on stimuli | Exploratory |
| Recognition | Hits and false alarms | Exclusion and exploratory |
| Rated familiarity and wanting | 1–7 on 8 unseen stimuli | Convergent validity |

---

## 12. Analysis

### 12.1 Coding

`viewer` = +0.5 for segment A (18–24) and −0.5 for segment B (40–55). `pool` = +0.5 for stimuli from A's creator sphere and −0.5 for B's. `d` is relative familiarity standardised within pool (§6.1). `pos_z` is trial position and `logdur_z` is log duration, both standardised.

### 12.2 Confirmatory H1

```
stay3 ~ viewer * d + viewer * pool + pos_z + logdur_z
        + (1 + d + pool | participant) + (1 + viewer | video)
```

Binomial GLMM, logit link, fitted with `lme4::glmer` (Laplace, `bobyqa`) in R. The script is `analysis/confirmatory.R`.

- **H1a, manipulation check:** the `viewer:pool` coefficient is positive (each segment stays longer on its own creator sphere's videos). One-sided α = .05. Expected to succeed. If it fails, H1b is still reported, but the write-up says the pools did not capture audience taste.
- **H1b, the theory test:** the `viewer:d` coefficient is positive. Within a pool, the more a video resembles the 18–24 feed relative to the 40–55 feed, the larger the 18–24 audience's advantage in staying past 3 s. One-sided α = .05.
- **If the model doesn't converge** (singular fit or convergence warning), simplify in this order: (1) drop random-effect correlations; (2) drop the participant slope on pool; (3) drop the participant slope on d. The video slope on viewer is never dropped, because it carries the by-video error for `viewer:d`. If nothing converges, refit the full model with `glmmTMB`.
- **Software:** R ≥ 4.4, lme4 ≥ 1.1-35, glmmTMB ≥ 1.1-10. Exact versions recorded by `sessionInfo()`.

### 12.3 Smallest effect of interest and the decision table

The SESOI is **b = 0.3** on the `viewer:d` coefficient: a 0.3 log-odds gap between the segments per SD of relative familiarity. At a 60% base rate, that's about +3.6 points of staying for one segment and −3.6 for the other, a 7-point gap per SD. It is set by two things: it is the smallest effect wave 1 can detect with reasonable power, and anything smaller would be hard to use when deciding what to show an audience, because creator and follower effects in the field are far larger.

All decisions read off the 90% confidence interval for `viewer:d`:

| 90% CI for `viewer:d` | Conclusion |
| --- | --- |
| Lower bound > 0 | **H1b supported** (one-sided p < .05) |
| Inside (−0.3, 0.3) | **Equivalent to zero:** any effect is smaller than the SESOI in both directions (TOST, α = .05) |
| Upper bound < 0.3, lower bound ≤ −0.3 | Not supported, and any positive effect is smaller than 0.3 |
| Otherwise | **Inconclusive** at this sample size. Wave 2 replicates with new stimuli (§18). |

If the Wald and profile-likelihood intervals disagree about the conclusion, the profile interval decides.

### 12.4 Power

From `power-sim/power_sim.py` (min-F′ lower bound to by-video upper bound, two-sided α = .05, 500 replications; assumptions in the round-1 methods critique (kept privately) §2.3), rerun for realistic trial counts:

| Analysable | Videos | Videos per person | b = 0.25 | b = 0.3 |
| --- | --- | --- | --- | --- |
| 110 | 80 | 32 | 0.40–0.67 | 0.56–0.79 |
| **110** | **80** | **36** | **0.42–0.69** | **0.64–0.85** |
| 125 | 80 | 36 | 0.47–0.74 | 0.70–0.88 |
| 140 | 80 | 36 | 0.49–0.78 | 0.70–0.89 |
| 125 | 80 | 40 | 0.55–0.78 | 0.72–0.88 |
| 140 | 80 | 40 | 0.51–0.79 | 0.78–0.93 |

These are two-sided figures. The full-design simulation in §12.5 uses the preregistered one-sided α = .05 and the simulated fixed-time feed (median 34 videos per person). Over 100 simulated waves, a calibrated method has power of about **0.88** for b = 0.3 (0.89 for the two-way cluster-robust GLM, 0.74 for the conservative min-F′). If the true effect is zero, the 90% CI lands inside ±0.3, and so declares equivalence, about 89% of the time. These figures rest on the critique's variance assumptions, which the pilot checks. Wave 1 is underpowered for effects below about 0.25. The write-up states this before the results.

### 12.5 Python cross-check and its calibration

Python has no maximum-likelihood GLMM with crossed random slopes. `analysis/simulate_and_fit.py` simulates wave 1 (fixed-time feed, triplet ordering, checks, exclusions) and fits the H1 model four ways: statsmodels' `BinomialBayesMixedGLM` (variational Bayes, crossed variance components without correlations), a logistic GLM with two-way cluster-robust SEs, GEE clustered on participant only, and min-F′. It then repeats this on 100 simulated waves under b = 0 and b = 0.3 to measure each method's false-positive rate and power. Results (`analysis/simulate_and_fit_output.txt`):

| Method | False positives (b = 0) | Power (b = 0.3) |
| --- | --- | --- |
| VB-GLMM (`BinomialBayesMixedGLM`) | 0.09 | 0.93 |
| Logistic GLM, two-way cluster-robust | 0.04 | 0.89 |
| GEE, participant clusters only | 0.06 | 0.90 |
| min-F′ | 0.00 | 0.74 |

The VB fit gets the estimate right (mean 0.296 for a true 0.3), but its posterior SD is about 20% too small, so it rejects too often. It is not used for inference. The two-way cluster-robust GLM is calibrated and is the Python cross-check. R/lme4 stays the preregistered primary, and `confirmatory.R` must be run on `analysis/simulated_wave1.csv` once R is installed, before the preregistration goes in.

One single simulated wave is worth noting: with the default seed and a true b of 0.3, every method estimated about 0, and the VB interval wrongly declared equivalence. That is the about-1-in-10 miss the power figure allows. It is a reminder that one wave is one draw, which is why wave 2 replicates H1.

### 12.6 Robustness analyses (preregistered, not confirmatory)

1. Add `viewer ×` presenter age band, face present, UK accent, log followers and audio type to the H1 model. If `viewer:d` shrinks a lot, part of the effect runs through who appears on screen. This is reported as a mechanism question, not a refutation, because who appears on screen is part of what a feed looks like.
2. Refit on the **no-face subset** (hands-only and no-person videos).
3. Replace CLIP familiarity with DreamSim familiarity.
4. Exclude participants who said the sound was off ("Mostly" or "No").
5. Refit `viewer × d` on the discrete-time swipe hazard (0.5 s bins, natural spline of time with 4 df, same random effects).
6. Logistic GLM with two-way cluster-robust SEs (population-averaged; its coefficient is attenuated, so only its sign and significance are compared).

### 12.7 Secondary H5: within-session habituation

```
stay3 ~ simprev_z + meansim_z + pos_z + logdur_z
        + (1 + simprev_z || participant) + (1 | video)
```

`simprev` is the CLIP cosine between a video and the one before it in that participant's feed. `meansim` is the video's mean similarity to all other stimuli, which removes the part of `simprev` that belongs to the video itself. What is left varies only with the randomised order, so the effect is causal. Trials right after a warm-up or a check have no stimulus before them and are left out. Prediction (from the review's H5): higher similarity to the previous video lowers staying. The test is two-sided at α = .05, with Holm correction across the secondary family (H5 and the three secondary outcomes for H1b).

### 12.8 Exploratory

Everything else, labelled as exploratory: novelty curve shape (H2, for pooling later), hook vs body familiarity (H3), the sound and text familiarity scores, recognition by familiarity, likes, videos seen, and the convergent-validity model `rating ~ fam_own_z + fam_other_z + (1 | participant) + (1 | video)`.

---

## 13. Exclusions

**Participant level.** Applied by script and frozen before the outcome data is opened.

| Rule | Why |
| --- | --- |
| Failed **both** instructed checks | Not attending to the feed |
| Recognition 4 of 8 or fewer correct (at or below chance) | Not encoding what they saw |
| Fewer than 10 analysable trials | Too little data to contribute |
| Failed the device gate or sound check | Never entered the feed (screened out) |
| Took part in the seeding task or pilot, or took part twice | Prior exposure; caught by Prolific's exclusion list and the random code |

Failing **one** check is not an exclusion. The simulation suggests about 11% of participants are excluded overall. An attentive participant with 85% recognition accuracy is wrongly excluded by the recognition rule about 2% of the time (6% at 80% accuracy). The pilot's hit and false-alarm rates show whether 8 items are enough.

**Trial level.**

- warm-ups and instructed-check clips (never analysed)
- `autoplay_error`, or the video never reached `playing`
- `startup_delay` over 2 s
- more than 1 s of buffering in the first 3 s of playback
- page hidden or phone turned to landscape during the trial
- `ended_by_timer` with less than 3 s of playback
- `auto_advanced` trials inside an idle run (3 or more auto-advanced trials in a row)
- every trial of a stimulus deleted during the study

If idle runs cover more than half of a participant's feed time, the participant is excluded too.

---

## 14. Covariates in the models

The confirmatory model has only `pos_z` and `logdur_z`. Video-level main effects (quality, faces, sound, followers) are absorbed by the video random intercept, and because every video is seen by both segments, anything that affects both segments equally cancels out of `viewer × d`. What does not cancel is a covariate that itself interacts with the viewer's segment. Those are handled in the robustness model (§12.6), not the confirmatory one, so that the confirmatory test stays simple and fixed.

---

## 15. Ethics, data protection and rights

### 15.1 Ethics review

Wave 1 needs an independent review before the seeding task on 5 Jan. The routes, best first, are in the owner's private decision log #2. If a university collaborator's committee can't approve in time (likely over the holidays), the floor is a written self-assessment against the BPS Code of Human Research Ethics, reviewed and signed by a named, credentialed academic outside the project, and posted on OSF. It is always described as "independent ethical review by [name]", never as "ethics approval". If no review is signed by 5 Jan, every date moves back one week.

### 15.2 Data protection

- Aru is the data controller. Register with the ICO (data protection fee, tier 1) before 5 Jan.
- Lawful basis: legitimate interests (UK GDPR Art 6(1)(f)) for research, with Art 89 safeguards. Consent is still taken for taking part, because research ethics needs it.
- Stored: random participant code, segment, device class, OS family, browser family, viewport, playback and touch events, answers. Not stored: name, email, contact details, camera, microphone, location, full user-agent, free text.
- The Prolific ID ↔ code table is used for payment and withdrawal, then deleted 30 days after the last session (about 21 Feb).
- Seeding links are stored as video IDs with a segment label only. Creator handles are pseudonymised.
- Open data: the anonymised trial table, the scores and the video IDs (IDs only, because a TikTok URL contains the handle) are published on OSF **after** the withdrawal window closes. The results report can come out earlier.
- Creators: a public privacy notice for the study explains the corpus and gives an opt-out contact. A creator who asks is removed from the corpus and from the released ID list.

### 15.3 Rights and the non-commercial condition

- **Showing videos:** only through TikTok's own embed player, which serves the creator's public post under TikTok's terms. The study never hosts or streams a copy.
- **Analysis copies:** made under CDPA s29A for computational analysis in non-commercial research. Local only, deleted after feature extraction, never shared or published.
- **Non-commercial statement (goes on OSF):** "This study is non-commercial research. Its corpus, analysis copies and scores are not used for client work, products, paid services or work samples. Findings, code, scores and video IDs are published openly." The harness's design document still describes a work-sample purpose; Aru should update that line before 5 Jan so the record is consistent.
- **Segments, not "ICPs":** the protocol uses "audience segment" throughout.

---

## 16. Budget

Prolific cost per participant = pay × (1 + fee × 1.2), where the fee is 42.8% (corporate) or 33.3% (academic) and VAT is charged on the fee. Check both rates when the account is opened.

| Item | People | Pay each | Corporate rate | Academic rate |
| --- | --- | --- | --- | --- |
| Seeding (5 min) | 50 | £0.75 | £56.76 | £52.48 |
| Pilot (14 min) | 16 | £2.10 | £50.86 | £47.03 |
| Main (14 min), cap | ≤ 122 | £2.10 | ≤ £387.78 | ≤ £358.58 |
| **Prolific total** | | | **≈ £495** | **≈ £458** |
| ICO data protection fee (annual, covers every wave) | | | £52 | £52 |
| Hosting, Monid (free tier), embedding (laptop) | | | £0 | £0 |

At the academic rate, the £37 saved would fund about 12 more main-study participants. Contingency and the ICO fee are the budget decision in the owner's private decision log #1.

---

## 17. Timeline, 9 Dec 2026 to 31 Jan 2027

| Dates | Work | Gate |
| --- | --- | --- |
| Wed 9 – Fri 11 Dec | Aru makes the five decisions. Sends the Prolific question. Registers with the ICO. Writes to possible collaborators and a reviewer. Installs R and runs `confirmatory.R` on the simulated CSV. | Prolific's answer |
| Mon 14 – Fri 18 Dec | Engineering spike on 4 phones; playback mode chosen. Seeding page built. Scoring module (letterbox, 1 fps, CLIP) built and tested on 20 public videos. Ethics packet (this protocol, `CONSENT.md`, the data plan) sent to the reviewer. Update the harness design doc's purpose line. | Spike result |
| Mon 21 Dec – Sun 3 Jan | Holiday. Feed-lab app built at a gentle pace. OSF project drafted. **No data collection**, because holiday feeds are atypical. | |
| Mon 4 Jan | Post the **stage-1 registration** on OSF: N-building rules, seeds, gate thresholds. Fund Prolific. | Ethics review signed |
| Tue 5 Jan | Seeding task live, both segments | |
| Wed 6 – Thu 7 Jan | Resolve links, split creators, fetch N-creators' posts (Monid, about 200 calls over 2 days), download analysis copies, extract frames. | Gate 0 |
| Fri 8 Jan | Score N; run the separability gate | **Gate 1** |
| Mon 11 – Wed 13 Jan | Fetch stimulus candidates (posted 4–12 Jan); content screening; score; sample 80 + lures; human-code covariates; **freeze and hash scores**; app test on 4 phones with the real stimuli | Freeze |
| Thu 14 – Fri 15 Jan | Pilot, 16 people | |
| Mon 18 Jan | Pilot review (operational numbers only); fix bugs; tag the app version | |
| Tue 19 Jan | **Submit the full preregistration on OSF** | Timestamp |
| Wed 20 – Fri 22 Jan | Main collection, in batches; daily availability check | Stopping rule |
| Mon 25 – Wed 27 Jan | Apply exclusions by script; freeze the analysis dataset; run `confirmatory.R`; deviations log | |
| Thu 28 – Sat 31 Jan | Write and post a short open results report, whatever the result | |
| About 21 Feb | Withdrawal window closes; delete the ID table; publish the anonymised data and scores | |

The slack is thin in one place: ethics review over the holidays. If the review isn't signed by 4 Jan, everything moves one week and the report lands on 7 Feb.

---

## 18. After wave 1: the continuous loop

Wave 1 answers one question. The loop below turns it into a study that keeps running.

### 18.1 Monthly lab waves (about £500 each, from March)

- **Same pair, same topic, until H1 is settled.** Wave 2 is a direct replication of H1 with a fresh random stimulus sample, which is the stronger test because a new sample of videos generalises across stimuli.
- **Each wave** draws a fresh stratified-random sample of about 64 stimuli plus the 16 anchors, so stimuli accumulate toward the roughly 300 videos and 500 participants that the curve-shape questions need.
- **Fresh N every month** from real exposure: an optional, separately consented step at the end of each session asks for 3 public food videos from the participant's own feed, with a small bonus (about £0.30). That replaces most of the seeding task from wave 2.
- **New segment pairs** only once the pooled H1 result for the current pair is settled.

### 18.2 Pooled waves for H2 and H4

- **H2 (inverted U):** tested on the pooled waves with the two-lines test (Simonsohn 2018) and a spline, against numeric band edges preregistered before wave 2. Pooled looks after waves 3, 4, 5 and 6, with O'Brien–Fleming α-spending (Lan–DeMets), so the total false-positive rate stays at .05.
- **H4 (returning novelty):** needs a formative set F for each segment, an era-matched or degraded F so that "looks old" is not mistaken for "feels familiar from childhood", a technical-quality covariate, and stimuli sampled on purpose to be high on F and low on N. The model is `stay3 ~ simF + simN + covariates`, with the two similarities modelled separately rather than as a difference score. Design work starts after wave 2.
- **H6 (faces vs scenes)** waits until the pooled stimulus count reaches about twice what H2 needs.

### 18.3 Own-account trial reels

When Aru chooses to post, from a personal, non-commercial account: pairs of the same reel that differ only in a preregistered familiarity change (for example, a typical vs a band-edge opening), posted as Instagram Trial Reels so the first viewers are non-followers. The comparison is per impression: skip rate (share of views skipped in the first 3 s) and the retention curve, never total views. Pairs are pooled. Agreement in direction with the lab is the test. YouTube Shorts pairs and the YouTube Analytics `audienceWatchRatio` metric add a second platform.

### 18.4 The monthly corpus

The harness's corpus collector (`harness/corpus/`, already built) runs on the food topic with a fixed creator panel as the main sample, flops included. Each month it scores new videos and **preregisters predictions** of day-7 performance relative to each creator's own baseline, then scores those predictions a week later. It is described as typicality and engagement, never as attention.

### 18.5 SnapUGC for H7 (free, early)

SnapUGC gives a real attention outcome (ECR, the share who stay past 5 s, and NAWP) on about 120k videos. The plan:

1. Score every video against a **global** N, with a temporal split (and a creator-disjoint split if creator IDs exist).
2. Hash and post the scores **before** joining the outcome columns.
3. Test H2's curve shape on ECR and NAWP.
4. Test H7: do the taste scores add prediction beyond duration, a sensation score and a generic engagement predictor? Held-out ΔSROCC, nested models. The strongest generic predictor (LMM-EVQA) needs a rented GPU, so start with the challenge's own baseline.

The Tsinghua per-user dataset allows a personal-history version of H1 (does a video's similarity to *this user's* past views predict their watch time?), preregistered the same way.

### 18.6 Every quarter

Re-run the separability gate and the convergent-validity check on fresh N, and post a short open report with the anonymised data and scores.

---

## 19. What wave 1 can and cannot claim

**Can claim:** whether, among food videos, a video's audience-relative visual familiarity changes the first-seconds decision to keep watching, measured in a controlled feed without social proof, with about 0.75–0.9 power for a 7-point effect per SD (depending on the method and the variance assumptions), and with an equivalence test if the effect is absent.

**Cannot claim:**

- that exposure *causes* the effect, as opposed to sub-topic interests that shape both the feed and the watching
- anything about the inverted U (H2), returning novelty (H4), faces vs scenes (H6) or incremental validity (H7)
- absolute attention levels on real TikTok, where an algorithm and social proof add their own effects
- effects beyond food, these two age groups and the UK.

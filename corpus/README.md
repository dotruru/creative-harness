# Attention corpus

`harness/corpus/` collects field data for the human study, in two separate parts:

- **An exploratory topic corpus.** For each content topic in [`corpus/topics.yaml`](topics.yaml), it runs newest-first TikTok searches through Monid's free endpoints. It then fetches each creator's recent videos as a baseline and their follower counts, and takes fresh snapshots of every video's counts about 1, 3 and 7 days after posting. Food is sampled deeper (`weight: 3`), because the first lab wave holds the topic at food and varies the audience.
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

The data stays in `corpus/data/`, which is gitignored. Releases hold video ids only, with no handles, URLs or captions. Nothing is collected while logged in, and no video files are redistributed. [`PRIVACY.md`](../PRIVACY.md) covers what is kept, the legal basis and how to opt out.

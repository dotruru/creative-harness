# Public datasets and baselines for testing whether embedding familiarity and novelty scores predict short-video attention (state on 21 December 2026)

How to read this file: every bullet under "Cited Findings" comes from a page that was opened during this research, and the link is that page. "Abstract only" or "search-result level" is written where the full page was not read. Nothing was downloaded; Google Drive and Hugging Face pages were opened only to read the listing. T1 = content-level test, T2 = user-level test, T3 = session-level test.

## T1: Are SnapUGC and the VQualA 2025 data still usable, how are ECR and NAWP defined, what are the best scores, and which other datasets carry a per-video retention or watch-time label?

### Takeaway

SnapUGC / VQualA 2025 is the only public dataset found with raw short videos plus a real watch-based label per video; its video archive was still listed on Google Drive on 21 December 2026 (about 145 GB for the training videos), no licence is stated anywhere, and it carries no creator ids, timestamps or viewer data in anything that was read. The best published score is still the 2025 challenge winner (SROCC 0.707, PLCC 0.714 on the hidden test set); a December 2026 Meta preprint reaches the same level (0.705 / 0.708) on its own split of a 48,000-video subset, and no 2026 edition of the challenge was found.

### Cited Findings

**Dataset table (content-level labels)**

| Dataset | Content released | Attention label | Creator id / time | Licence, gate | Size | Supports |
|---|---|---|---|---|---|---|
| SnapUGC (ECCV 2024) | Raw videos, title, description | ECR and NAWP, aggregated over more than 2,000 viewers per video | None mentioned | None stated; open Drive links | 90,000 videos, 10–60 s | T1 (global reference set only) |
| VQualA 2025 EVQA-SnapUGC | Raw videos (zip parts on Drive and Baidu), title, description | ECR only, rank-normalised; test labels hidden | None mentioned | None stated; open links | 120,651 videos (106,192 / 6,000 / 8,459), 5–60 s; training videos about 145 GB | T1 |
| TTCC v0.2.0 (TikTok ads) | Video and cover files, ad text | `retention_curve`, CTR and CVR curves per ad | Brand name; scrape timestamps | "tiktok-creative-center-research-only" | 61.8k ads (49.5k / 6.11k / 6.2k) | T1 (ads only; documentation thin) |
| YouTube engagement, Wu et al. 2018 | Ids and metadata only, no video files | `avgWatch`, daily watch time, views | Channel id, `publishedAt` | Repo is MIT; data licence not stated separately | 5,331,204 videos, 4.6 GB compressed | T1 only after re-fetching 2016 videos |
| YTShorts-92K (Nov 2026) | Ids, transcript, 80 hand-built features | Views, likes, comments only | 345 creators, `publishedAt` | CC0, Kaggle | 92,654 Shorts | Weak proxy for T1 |
| vRetention (MMSys 2024) | Not verified | Audience-retention curves, YouTube and Bilibili | Not verified | Not verified | 229,178 curves | Possibly T1; not verified |

SnapUGC

- 90,000 Snapchat Spotlight videos of 10 to 60 seconds, each with more than 2,000 views; labels are aggregated and "the dataset does not contain individual viewers' history or personal information". The paper does not give the country or the collection dates. [Li et al., "Delving Deep into Engagement Prediction of Short Videos", ECCV 2024](https://arxiv.org/abs/2410.00289)
- ECR is the probability that watch time exceeds 5 seconds. NAWP = min((AWT − f_min(d)) / (f_max(d) − f_min(d)), 1), with f_max(d) = 0.556·d + 5.64 and f_min(d) = 0, where d is the video duration and AWT the average watch time. ECR and NAWP correlate at 0.926, and both are bimodal. [Li et al. 2024](https://arxiv.org/abs/2410.00289)
- The task is framed as content-only, "independent of user, creator, or contextual cues". The paper also says the labels are conditional on the platform's recommender. [Li et al. 2024](https://arxiv.org/abs/2410.00289)
- Split is 90% train, 10% test. Reported results (SRCC / PLCC): the paper's full model 0.696 / 0.701 on NAWP and 0.675 / 0.688 on ECR; DOVER 0.635 / 0.636 and 0.619 / 0.622; VSFA 0.609 / 0.615 and 0.576 / 0.591; FastVQA 0.587 / 0.590 and 0.581 / 0.585. Scores from pretrained video-quality models correlate with average watch time at only 0.07 to 0.31. [Li et al. 2024](https://arxiv.org/abs/2410.00289)
- Feature ablation on NAWP SRCC: video-quality features 0.625, plus background sound 0.636, plus title and description 0.651, plus caption features 0.689, full model 0.696. Adding duration as an input helps raw watch percentage but not NAWP (0.696 falls to 0.689). [Li et al. 2024](https://arxiv.org/abs/2410.00289)
- The repository's dataset readme holds only two Google Drive links (train set and validation set). It states no licence, no form and no size. [SnapUGC_Engagement repository](https://github.com/dasongli1/SnapUGC_Engagement)

VQualA 2025 challenge (ICCV 2025 workshop)

- 120,651 videos of 5 to 60 seconds with more than 2,000 views: 106,192 train, 6,000 validation, 8,459 test, each with a creator title and description. The target is ECR only, and "the ECR used in this challenge is derived from normalizing the ranking of real ECR" to protect creators. 97 participants, 15 valid test submissions. [VQualA 2025 EVQA-SnapUGC challenge report](https://arxiv.org/abs/2509.02969)
- Final score = 0.6 × SROCC + 0.4 × PLCC. Leaderboard (final / SROCC / PLCC): ECNU-SJTU VQA 0.710 / 0.707 / 0.714; IMCL-DAMO 0.698 / 0.696 / 0.702; HKUST-Cardiff-MI-BAAI 0.680 / 0.677 / 0.684 (visual only); MCCE 0.667 / 0.666 / 0.668; EasyVQA 0.667 / 0.664 / 0.671 (frozen CLIP + BEATs + BERT, 11M trainable parameters); Rochester 0.449 / 0.405 / 0.515; brucelyu 0.441 / 0.439 / 0.444 (text only, XGBoost on MiniLM embeddings); organisers' baseline 0.660 / 0.657 / 0.665. [Challenge report](https://arxiv.org/abs/2509.02969)
- The competition page shows the development phase from 24 May 2025, the test phase from 28 June 2025 and the end on 6 July 2025. On 21 December 2026 it is closed and lists no post-challenge phase. Its Terms and Conditions tab could not be read. [CodaLab competition 23005](https://codalab.lisn.upsaclay.fr/competitions/23005)
- The winner's repository (Apache-2.0 code) links the raw video files: training videos on Google Drive and Baidu, validation videos on Google Drive and Baidu, and the label CSVs through the two SnapUGC Drive links. [LMM-EVQA repository](https://github.com/sunwei925/LMM-EVQA)
- The Google Drive training-video folder opened on 21 December 2026 without a login. It lists 15 files dated 23 May 2025: `train_videos_split.z01` to `.z14` at 9.77 GB each and `train_videos_split.zip` at 8.06 GB. [Google Drive folder](https://drive.google.com/drive/folders/134gJflcaQ7Dhg5EUKfLdeXW61fj1fiNo)
- Single-model results on the challenge test set (SROCC / PLCC / final): VideoLLaMA2 with audio 0.691 / 0.701 / 0.695; Qwen2.5-VL 0.665 / 0.662 / 0.664 with token output and 0.674 / 0.679 / 0.676 with a regression head; the 2024 SnapUGC model 0.657 / 0.665 / 0.660; MinimalisticVQA 0.587 / 0.582 / 0.585. The models read only the first eight frames, because ECR is about the first 5 seconds. Training on 60% of the data gives 0.687 against 0.691 on all of it. [Sun et al., "Engagement Prediction of Short Videos with Large Multimodal Models"](https://arxiv.org/abs/2508.02516)

2026 follow-up

- A Meta preprint (v2, 10 December 2026) used "48,000 items of the original 106,000 due to expiry of the original videos", with its own random 90/10 split, four frames plus title and description and no audio. ECR results (SRCC / PLCC): title and description length regression 0.230 / 0.171; frozen Qwen3-VL-2B embedding with a linear layer 0.637 / 0.640; frozen 8B embedding with an adaptation head 0.666 / 0.674; end-to-end LoRA fine-tune of Qwen3-VL-8B 0.705 / 0.708. No code or weights are announced. [Meta, "Objective vs. Subjective Content Understanding", arXiv 2612.14174](https://arxiv.org/abs/2612.14174)
- The same paper finds that a model trained on randomly distributed traffic loses 18.9% when tested on production traffic (0.444 against 0.548), and that a content embedding is "worth at most about one hour of early engagement traffic". Both results are on Meta's proprietary data. [arXiv 2612.14174](https://arxiv.org/abs/2612.14174)

Other datasets with a per-video watch label

- TTCC v0.2.0 on Hugging Face: 61.8k TikTok ads taken from the TikTok Creative Center top-ads pages, with video and cover files, ad text, brand and industry, duration, like / comment / share counts, and list-valued `retention_curve`, `ctr_curve`, `cvr_curve`, `clicks_curve` and `conversion_curve`. Licence tag "tiktok-creative-center-research-only". The card prose was not visible, so the units and time axis of the curves are undefined, and no paper is linked. [liangyuch/ttcc-v0_2_0](https://huggingface.co/datasets/liangyuch/ttcc-v0_2_0)
- YouTube engagement dataset: 5,331,204 videos from 1,257,412 channels, published 1 July to 31 August 2016, 4.6 GB compressed. Fields include channel id, `publishedAt`, duration, daily views, daily watch time and `avgWatch`. No video files or thumbnails. Download through Harvard Dataverse (doi:10.7910/DVN/L3UWZT) and a Google Drive folder. [youtube-engagement repository](https://github.com/avalanchesiqi/youtube-engagement); paper: [Wu, Rizoiu and Xie, "Beyond Views", ICWSM 2018](https://arxiv.org/abs/1709.02541)
- YTShorts-92K: 92,654 YouTube Shorts from 345 creators, published 1 January 2025 to 30 April 2026, CC0 on Kaggle. It states that watch time and retention "cannot be accessed through the public API", so the labels are views, likes and comments. The 80 hand-built features correlate with views at |r| ≤ 0.08. [YTShorts-92K, arXiv 2611.13002](https://arxiv.org/abs/2611.13002)
- YouTube "most replayed" heatmaps: a 2026 null-result study used 48 videos; a heatmap is 100 markers per video scaled to 0–1, with split-half reliability near 0.82 and a strong video-position artifact (a spurious r = 0.47 under coarse detrending). Only popular videos have heatmaps, and video download was blocked for the authors. This label varies within a video, not across videos. [arXiv 2607.01400](https://arxiv.org/abs/2607.01400)
- vRetention is cited as "A user viewing dataset for popular video streaming services", MMSys 2024, pages 313–318, an analysis of retention curves for more than 200,000 videos. [Reference list of arXiv 2603.22663](https://arxiv.org/abs/2603.22663). A search result describes it as 229,178 audience-retention curves from YouTube and Bilibili. [University of Illinois dissertation record, search-result level](https://ideals.illinois.edu/items/131600)
- VLEngagement is described as 4,046 scientific video lectures with normalised median and average watch time. This is a secondary description; lectures are not short video. [Sun et al. 2025, related work](https://arxiv.org/abs/2508.02516)

### Inferences

- T1 can run today on VQualA 2025 train plus validation. The test labels are hidden and the server is closed, so the experiment needs its own frozen split of the 106,192 training videos; scores on that split are comparable to the Meta preprint's protocol, not to the challenge leaderboard.
- Nothing that was read gives SnapUGC a creator id or a timestamp. If the CSV confirms this, two repo rules cannot be met on this dataset: the split cannot be by creator, and the reference set N cannot be time-lagged. T1 on SnapUGC is then a global-reference test only, and that limit has to be written into the preregistration.
- The challenge label is a rank-normalised ECR. Curve-shape tests (inverted U) should therefore be run on ranks or quantile bins, not on raw label values.
- Because the label is conditional on Snapchat's recommender (the paper says so, and the Meta paper measures a 19% train/serve policy gap), a positive T1 result shows that familiarity predicts attention among videos the recommender chose to show, not attention under random exposure.
- TTCC is the only candidate found for a second T1 dataset with a retention label and timestamps. It needs a manual check of the card and the curve definition before it can be trusted.

### Gaps

- The SnapUGC and VQualA CSV columns were not opened, so the absence of creator ids and dates is not confirmed. The validation CSV may or may not contain labels.
- No licence or terms of use were found for SnapUGC or the VQualA data. The CodaLab terms tab was unreadable.
- The Baidu links, the validation-video Drive file and the SnapUGC CSV Drive links were not opened. Archive integrity cannot be checked without downloading. The Drive listing (still present) and the Meta statement (videos expired, 48,000 left) were not reconciled; Meta may have fetched from original URLs.
- Country and collection dates of SnapUGC are not stated in the paper.
- No VQualA 2026 edition or other 2026 leaderboard was found. Lacuna's benchmark search has no SnapUGC entry. Absence of a result is not proof that none exists.
- vRetention's download location, licence and whether Shorts can be isolated were not verified. No livestream dataset (KuaiLive, Bilibili) was opened.
- The LMM-EVQA paper's text says the ensemble's final score is 0.714 while its table gives 0.710 (0.714 is the PLCC). The table matches the challenge report.

## T2 and T3: Which per-user short-video datasets include both content and watch duration, is the content raw or an opaque embedding, and are user attributes present?

### Takeaway

Only one public dataset combines raw video, per-user watch time, timestamps, creator ids and user age: the Tsinghua FIB-lab ShortVideo dataset (10,000 Kuaishou users, 153,561 videos, 3.2 TB). KuaiRand is the only one with randomised exposure, and KuaiRec the only fully observed one, but both release captions and tags instead of pixels; VK-LSVD is the largest and most openly licensed but gives only a 64-dimension embedding from an unnamed model. MicroLens, Tenrec and NineRec cannot support T2 or T3 because they have no watch duration.

### Cited Findings

**Dataset table (per-user logs)**

| Dataset | Platform, dates | Users / items / interactions | Watch label | Content | Time order | Creator id | User attributes | Random exposure | Licence, gate | Download | Supports |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ShortVideo (Tsinghua FIB-lab) | Kuaishou, China; sample date 17 Sep 2022 | 10,000 / 153,561 / 1,019,568 | Watch time (s), effective view (> 3 s); duration in video table | Raw mp4, ResNet and ViT features, ASR text, titles, categories | `exposed_time` Unix | Hashed `author_id` | Gender, age, city tier and others | No | None stated on repo; login printed on the page | 3.2 TB | T2, T3 with real pixels |
| KuaiRec | Kuaishou, China | Small 1,411 / 3,327 / 4.68M (99.6% dense); big 7,176 / 10,728 / 12.5M | `play_duration`, `video_duration`, `watch_ratio` | Captions, cover text, tags, categories; no pixels | `timestamp` | `author_id` | `gender`, `age_range` (added Jan 2026) | No, but small matrix is fully observed | CC BY-SA 4.0 | Size not noted | T2, T3 with text embeddings |
| KuaiRand | Kuaishou, China; 8 Apr–8 May 2022 | 27K: 27,285 / 32.0M / 322M; 1K: 1,000 / 4.37M / 11.7M; Pure: 27,285 / 7,551 / 1.44M | `play_time_ms`, `duration_ms`, `long_view` | Captions, cover text, tags (supplement); no pixels | `time_ms` | `author_id` | No age or gender | Yes, `is_rand`: 1,186,059 rows | CC BY-SA 4.0 | 46 GB / 4.3 GB / 194 MB | T2, T3 with text embeddings; only causal test |
| KuaiSAR | Kuaishou, China; 22 May–10 Jun 2023 | 25,877 / 6.89M / 14.6M rec actions | Playing time, duration | Text hashed to integers; no pixels | Timestamps | Author id | Encrypted only | No | CC BY-NC-SA 4.0 | Not noted | T3 with ids or categories only |
| VK-LSVD | VK, Russia; six months | 10M / 19.6M / 40.8B (subsets down to 10,000 users) | `timespent` (seconds, capped at 255), item `duration` | 64-d content embedding, model unnamed; no raw content | Weekly files in time order | `author_id` | Age, gender, geo | Not mentioned | Apache-2.0, open | 452 GB total | T2, T3 with the supplied embedding only |
| MicroLens | Unnamed platform; Jun 2022–Jun 2023 | 100K, 1M and 34M-user versions | None (comments only) | Raw video, audio, covers, titles | Comment timestamps | Not noted | Gender | No | No named licence | Not stated | None of T2, T3 |
| Tenrec | Tencent QK/QB, China; 17 Sep–7 Dec 2021 | QK-video 5.0M / 3.75M / 142M clicks | None ("watching times" is a count) | None | Row order only | No | Gender, age bins | No | Not verified | Not noted | None |
| NineRec | Bili, QB, TN and others | Bili_2M and downstream sets | Not specified; no watch time | Cover images, text | Partly | Not noted | Not noted | No | No named licence | Drive, Baidu, Zenodo | None |

Tsinghua FIB-lab ShortVideo

- 10,000 volunteer Kuaishou users aged 20 and over, 153,561 videos, 1,019,568 interactions, drawn from the first week of a six-month collection. Raw mp4 files total 3,998 hours and 3.2 TB. Also released: visual features (8 clips × 256 dimensions, ResNet and ViT), speech transcripts in two languages, English titles and three-level categories (37 / 281 / 382). [Shang, Gao, Li and Li, WWW 2025 Companion](https://arxiv.org/abs/2502.05922)
- Behaviour fields: user id, video id, `exposed_time` (Unix), date, hour, watch time in seconds, like, comment, follow, collect, forward, hate and effective view (more than 3 seconds). Video table: duration, hashed author id (81,870 authors), author follower count. User table: gender, age, phone price, city, community type and city level. [ShortVideo_dataset repository](https://github.com/tsinghua-fib-lab/ShortVideo_dataset)
- Access: a sampled dataset on a Tsinghua server with a username and password printed on the repository page, and a tiny version on Dropbox. No application form and no licence file. The paper mentions an "ImageNet license" and that original video URLs will be provided. [ShortVideo_dataset repository](https://github.com/tsinghua-fib-lab/ShortVideo_dataset); [paper](https://arxiv.org/abs/2502.05922)
- Sparse per user: 36.66% of users have 30 interactions or fewer. The paper's own benchmark is recommendation (best Recall@10 0.0238) and a filter-bubble analysis, not watch-time prediction. [paper](https://arxiv.org/abs/2502.05922)

KuaiRec

- Small matrix: 1,411 users × 3,327 videos, 4,676,570 interactions, 99.6% density. Big matrix: 7,176 × 10,728, 12,530,806 interactions, 16.3% density. Columns: `user_id`, `video_id`, `play_duration`, `video_duration`, `time`, `date`, `timestamp`, `watch_ratio`. Item side: `author_id`, video type, upload date, music id, tags, daily statistics, and a caption file with cover text, caption, topic tags and three-level categories. Licence CC BY-SA 4.0. [KuaiRec site](https://kuairec.com/); paper: [Gao et al., CIKM 2022](https://arxiv.org/abs/2202.10842)
- Files added on 3 January 2026: `user_features_raw.csv` with `gender` and `age_range` (example value "24-30") and a multi-label category file. No video, frame, thumbnail or visual embedding is released. [KuaiRec site](https://kuairec.com/)
- A December 2026 preprint reports 965,819 duplicate rows in the big matrix and uses 5 July to 5 September 2020 as the data window. [arXiv 2612.07549](https://arxiv.org/abs/2612.07549)

KuaiRand

- Three versions: 27K (27,285 users, 32,038,725 videos, 322,278,385 interactions, 46 GB), 1K (1,000 users, 4,369,953 videos, 11,713,045 interactions, 4.3 GB) and Pure (27,285 users, 7,551 videos, 1,436,609 interactions, 194 MB). Standard logs cover 8 April to 8 May 2022; the random log covers 22 April to 8 May 2022. Licence CC BY-SA 4.0. [KuaiRand site](https://kuairand.com/); paper: [Gao et al., CIKM 2022](https://arxiv.org/abs/2208.08696)
- Random exposure: 1,186,059 interactions come from the random policy in the 27K and Pure versions (43,028 in 1K), flagged by `is_rand`. Other columns: `time_ms`, `is_click`, `is_like`, `long_view`, `play_time_ms`, `duration_ms`, `tab` and more. User features hold activity levels and 18 encrypted fields, with no age or gender. Item features include `author_id`; a supplementary release adds captions and cover text. No visual content. [KuaiRand site](https://kuairand.com/)
- An audit paper explains that the randomisation replaces one item in a recommended list with a uniform draw from a pool of 7,583 videos, and that list position and the replaced item are not released. Mean clipped watch ratio is 0.133 for random rows and 0.336 for standard rows. [arXiv 2611.05006](https://arxiv.org/abs/2611.05006)

KuaiSAR

- 25,877 users, 6,890,707 items, 14,605,716 recommendation actions and 5,059,169 search actions from 22 May to 10 June 2023. Recommendation feedback includes playing time, likes, shares and follows with timestamps. Item text is hashed to integers; users have activity levels and two encrypted features. Licence CC BY-NC-SA 4.0. [Sun et al., CIKM 2023](https://arxiv.org/abs/2306.07705); [KuaiSAR site](https://kuaisar.github.io/)
- An unofficial Parquet mirror exists on Hugging Face with columns that include `user_id`, `item_id`, `duration_ms`, `playing_time` and `timestamp`. Seen in the Lacuna index entry only; the mirror page itself was not opened. [valeriol29/KuaiSAR](https://huggingface.co/datasets/valeriol29/KuaiSAR)

VK-LSVD

- 10,000,000 users, 19,627,601 items and 40,774,024,903 interactions over six consecutive months, in weekly files (week_00 to week_25). Licence Apache-2.0, 452 GB in total. Published subsets range from `up0.001_ip0.001` (10,000 users, 19,628 items, 47,976,280 interactions) to `ur0.01` (100,000 users, 407,854,360 interactions). [VK-LSVD dataset card](https://huggingface.co/datasets/deepvk/VK-LSVD)
- Interaction fields: `user_id`, `item_id`, `place`, `platform`, `agent`, `timespent`, `like`, `dislike`, `share`, `bookmark`, `click_on_author`, `open_comments`. Users: `age`, `gender`, `geo`. Items: `author_id`, `duration`. Embeddings: 64 dimensions, "trained strictly on content", producing model not named. The card mentions no session ids and no randomised exposure, and says there are "no repeated exposures of the same user–item pair". [VK-LSVD dataset card](https://huggingface.co/datasets/deepvk/VK-LSVD)
- The paper sets `timespent` as seconds capped at 255, reports a median of 9 seconds and defines a global temporal split (25 weeks train, 1 validation, 1 test). [Poslavsky et al., WWW 2026](https://arxiv.org/abs/2602.04567)

Datasets that do not support T2 or T3

- MicroLens: the interactions are comments with timestamps; "the platform does not directly provide user-video like and click interactions", and there is no watch time. It does release raw titles, covers, audio and video and user gender. Sizes: 100K (100,000 users, 19,738 videos, 719,405 interactions), 1M (1,000,000 / 91,402 / 9,095,620) and full (34,492,051 / 1,142,528 / 1,006,528,709). [Ni et al., MicroLens](https://arxiv.org/abs/2309.15379); [MicroLens repository](https://github.com/westlake-repl/MicroLens)
- Tenrec: fields are user id, item id, click, like, share, follow, video category, "watching times" (a count of watching behaviours, not a duration), gender and age in 10-year bins. No content and no timestamps. [Yuan et al., NeurIPS 2022 Datasets and Benchmarks](https://arxiv.org/abs/2210.10629)
- NineRec: cover images and item text for Bili, QB, TN and other sources, generic "user-item interactions", timestamps missing for QB and TN, no videos, no named licence. [NineRec repository](https://github.com/westlake-repl/NineRec). The VK-LSVD paper lists it as lacking watch-time signals. [Poslavsky et al.](https://arxiv.org/abs/2602.04567)
- A 2026 lab dataset: 50 participants aged 18 to 30 each watched 100 YouTube Shorts (20 categories, 4 to 81 seconds) in five sessions of twenty, with per-user viewing time. About 70% of views ended before 20% of the video. The download page shows only a OneDrive link, with no file description or licence. [Yen et al., arXiv 2603.22663](https://arxiv.org/abs/2603.22663); [dataset page](https://nvduc.github.io/shortvideodataset)

### Inferences

- T2 with the project's own image embeddings is possible only on ShortVideo. It is also the only dataset where the "formative set by age" idea can meet pixels, because it has both age and raw video.
- T2 and T3 on KuaiRec and KuaiRand are possible if the reference-set scores are computed on text embeddings of captions and tags. That tests the hypothesis with a different encoder modality, so it should be preregistered as a separate hypothesis, not as a replication of the image-embedding scores.
- KuaiRand's `is_rand` rows are the only place where "similarity to own history predicts watch ratio" can be tested without the recommender having chosen the item for that user. The same test on production rows of any dataset is confounded by the recommender already serving familiar items.
- KuaiRec's small matrix gives every user's response to every video, which allows the cleanest "own history against another user's history" comparison: the same video set is scored against each user's reference set.
- VK-LSVD can test the shape of the relation at scale under a permissive licence, but a null result there could be blamed on the unknown embedding, and a positive one cannot be attributed to visual similarity.
- T3 needs sessions. No dataset that was read releases a session id, so sessions would have to be rebuilt from time gaps (KuaiRand `time_ms`, KuaiRec `timestamp`, ShortVideo `exposed_time`). VK-LSVD has row order but no timestamp column in the card's field list, which makes gap-based sessions unavailable there.

### Gaps

- PixelRec, the ICME 2019 Douyin/TikTok challenge data, the WeChat Channels 2021 challenge data, RecFlow, REASONER and KuaiLive were not opened. Their availability on 21 December 2026 is unknown.
- KuaiRec's download size and exact date range were not read from its own page. KuaiSAR's exact column names were not read from its official page.
- The ShortVideo server was not tested, and whether all 3.2 TB or only a sample is downloadable is unclear from the wording "sampled dataset". The licence is not stated.
- Whether KuaiRand's supplementary captions cover all 32 million videos in 27K was not checked.
- The alphaXiv record flags a withdrawn second version of the KuaiSAR arXiv paper; the reason was not looked up.
- Tenrec's licence text was not found.
- No 2026 release was found that adds raw video to a Kuaishou-style watch log beyond ShortVideo; the search was not exhaustive.

## Which of these datasets have been used to study novelty, diversity, satiation or familiarity, and what did those papers find?

### Takeaway

No opened paper tests embedding similarity to a user's history against watch ratio, or looks for an inverted U, on any public short-video log. The existing work is about filter bubbles by category coverage, fatigue features inside recommender models, and creator-level familiarity; it gives indirect support for a familiarity effect and a clear warning that such effects are shaped by the recommender.

### Cited Findings

- Creator-level familiarity helps ranking: a December 2026 preprint adds an explicit familiar-or-new score offset and reports NDCG gains of 5.5% on KuaiRec, 5.6% on KuaiLive, 30.7% on Yambda, 0.9% on Twitch and 1.4% on a VTuber set. Familiarity there means the user previously watched another video by the same creator; it is id-based, not embedding-based. [arXiv 2612.07549](https://arxiv.org/abs/2612.07549)
- Fatigue from similar recent content: FRec states that "users may be tired of the recommendations that are too similar to the content they have been exposed to", builds a similarity matrix between the target item and history items as fatigue features, and reports gains of up to 0.026 AUC and 0.019 GAUC on two public datasets and one industrial dataset, plus an online test. Abstract only; the datasets are not named there. [Li et al., SIGIR 2024](https://arxiv.org/abs/2405.11764)
- Overexposure: CIRS models how repeated exposure to liked items leaves users "bored and less satisfied" and evaluates in KuaiEnv, a simulator built from a fully observed dataset. Abstract only. [Gao et al., TOIS 2023](https://arxiv.org/abs/2204.01266)
- Filter bubble on proprietary data: on one year of Chinese short-video logs (400 million interactions, 400,000 users), top-level category coverage declines over the year, and younger users, users in lower-tier cities and men show lower coverage. The dataset is not public. [Sukiennik, Gao and Li, WWW 2024](https://arxiv.org/abs/2403.04511)
- Filter bubble on the ShortVideo dataset: over seven days the bubble ratio is stable for active users and increases for inactive users. [Shang et al. 2025](https://arxiv.org/abs/2502.05922)
- Policy dependence on KuaiRand: category-level watch means from random rows and production rows differ (absolute MAE 0.1935, centred MAE 0.0491, rank correlation 0.7833); 72% of the squared error comes from within-video differences and 24% from video mix. [arXiv 2611.05006](https://arxiv.org/abs/2611.05006)
- Embedding similarity and behavioural similarity diverge, and the gap depends on distribution policy. [Meta, arXiv 2612.14174](https://arxiv.org/abs/2612.14174)

### Inferences

- T2 and T3 as specified appear to be untested on public data, so a clean run would be new evidence either way.
- FRec and CIRS are the nearest published precedent for T3 (similar recent content lowers engagement). Both embed the effect in a trained recommender, so neither reports the raw dose-response curve the hypothesis needs.
- The creator-familiarity result suggests a necessary control: embedding familiarity must add something after "has this user seen this creator before" is in the model, otherwise it only re-measures creator repeat.
- The KuaiRand audit implies that the T2 effect size should be reported separately for random and production rows, and that only the random rows bear on the causal reading.

### Gaps

- FRec and CIRS were read as abstracts only; the named datasets and any descriptive similarity-against-engagement curves were not checked.
- Four possibly relevant 2026 titles surfaced in search and were not opened: arXiv 2604.16419 (user exploration saturation), 2608.13990 (content depth), 2609.32839 (measurement gap) and 2612.13864 (re-ranking weights on KuaiRec).
- No paper was found that uses SnapUGC to study novelty or familiarity.
- The music-streaming and mere-exposure literature that the filter-bubble paper cites was not followed.

## What are the standard metrics and splits for watch-time prediction on these datasets, and what is duration bias and its standard fixes?

### Takeaway

Per-user watch-time work reports MAE and XAUC for watch time and AUC or GAUC and nDCG for a derived interest label, on time-ordered splits; content-level work reports SROCC and PLCC. Duration bias (longer videos collect more seconds but a lower fraction watched) is handled by transforming the label, and the fix closest to this project's needs is to compare each view only with views of videos of similar length.

### Cited Findings

- Duration bias and the family of fixes: play-completion ratio (watch time ÷ duration), WTG (watch-time gain within duration groups), D2Q (quantiles within duration groups), D2Co, and weighted logistic regression. CWM adds a counterfactual watch time that treats a fully watched video as a truncated observation. [Zhao et al., KDD 2024, CWM](https://arxiv.org/abs/2406.07932)
- CWM's protocol: KuaiRand-Pure (26,988 users, 6,598 videos of at most 400 seconds, 1,266,560 interactions), split by time into the first 14 days, the middle 7 and the last 10. Metrics are MAE and XAUC for watch time, AUC and nDCG@3 for an interest label. [CWM](https://arxiv.org/abs/2406.07932)
- CWM results on KuaiRand (MAE / XAUC): raw regression 22.100 / 0.683; completion ratio 20.974 / 0.697; D2Q 18.271 / 0.646; WTG 23.044 / 0.666; D2Co 22.262 / 0.662; CWM 17.738 / 0.714. Interest-label AUC: raw regression 0.661, D2Co 0.688, CWM 0.735, oracle 0.738. [CWM](https://arxiv.org/abs/2406.07932)
- Later results on KuaiRec watch time (MAE / XAUC): raw regression 7.634 / 0.534; weighted logistic regression 6.047 / 0.545; D2Q 5.426 / 0.565; CWM 3.452 / 0.580; TPM 3.456 / 0.571; CREAD 3.307 / 0.594; GR 3.196 / 0.614. On KuaiRec watch ratio: raw regression 0.385 / 0.691; CREAD 0.369 / 0.738; GR 0.333 / 0.753. About 80% of KuaiRec plays last 10 seconds or less. [Ma et al., GR, Kuaishou](https://arxiv.org/abs/2412.20211)
- Content-level equivalents: NAWP divides average watch time by a duration-dependent ceiling; the 2018 YouTube work defines relative engagement as the rank of watch percentage among videos of similar length. [Li et al. 2024](https://arxiv.org/abs/2410.00289); [Wu et al. 2018, as described in Sun et al. 2025](https://arxiv.org/abs/2508.02516)
- D2Q is described as splitting data by duration and learning a quantile regression, on a Kuaishou set of more than 1.3 billion interactions. Secondary description. [Sun et al. 2025, related work](https://arxiv.org/abs/2508.02516)
- VK-LSVD defines a global temporal split: 25 weeks train, 1 week validation, 1 week test. [Poslavsky et al., WWW 2026](https://arxiv.org/abs/2602.04567)
- Challenge metric for content-level prediction: 0.6 × SROCC + 0.4 × PLCC. [Sun et al. 2025](https://arxiv.org/abs/2508.02516)

### Inferences

- For T2 and T3 the outcome should be a duration-debiased label, fixed before scoring: the within-duration-bucket quantile of watch time (D2Q style) is the simplest, and raw watch ratio should be kept as a robustness check. Video duration should also enter as a covariate.
- The repo rule "splits by creator and by time" matches the field's time-ordered splits. It is stricter on creators; no opened watch-time paper splits by creator.
- The hypothesis test is not a leaderboard entry. The informative numbers are the increment in XAUC or GAUC when the taste scores are added to a baseline with duration, user and creator-repeat features, and the fitted curve shape.
- With 80% of KuaiRec plays at 10 seconds or less, most of the signal is in the skip decision. A binary "watched past 3 or 5 seconds" outcome is likely to be more stable than seconds watched, and it matches SnapUGC's ECR.

### Gaps

- The D2Q, WTG and D2Co papers were not opened; they are described through CWM and one related-work paragraph.
- The definition of GAUC was not read from an opened page.
- Later 2025–2026 methods were seen only as titles: CQE (2407.12223), 2504.07575, 2508.11086, EGMN (2508.12665), 2605.17863, 2606.01352, 2609.28383 and the VK mixture model (2608.23356).
- No opened paper gives a standard protocol for KuaiRand's random rows as a held-out test for watch time.

## Which strong, openly available generic engagement predictors could serve as the baseline, and are weights actually released?

### Takeaway

Two SnapUGC-trained predictors have released weights: the organisers' multi-feature baseline (SROCC 0.657, Google Drive and Baidu) and the winning LMM-EVQA models (single-model SROCC up to 0.691, Baidu only). No released memorability weights could be confirmed, and the strongest 2026 result has no public code.

### Cited Findings

- The SnapUGC repository's inference folder provides the VQualA baseline code and pretrained checkpoints on Google Drive and Baidu; it loads an `EVQA.pth` model plus caption, audio, quality and text-encoder components. [SnapUGC_Engagement repository](https://github.com/dasongli1/SnapUGC_Engagement)
- That baseline scores SROCC 0.657 / PLCC 0.665 on the challenge test set. [Challenge report](https://arxiv.org/abs/2509.02969)
- LMM-EVQA releases code under Apache-2.0, single-video test scripts, and weights for its VideoLLaMA2 and Qwen2.5-VL models on Baidu Yun only. [LMM-EVQA repository](https://github.com/sunwei925/LMM-EVQA)
- Backbones are VideoLLaMA2.1-7B-AV (trained on two A800 GPUs, one epoch) and Qwen2.5-VL-7B-Instruct (eight A800 GPUs, one epoch). Single-model test scores: 0.691 / 0.701 and 0.665 / 0.662. [Sun et al. 2025](https://arxiv.org/abs/2508.02516)
- Cheap reference points from the challenge: a frozen CLIP + BEATs + BERT model with 11M trainable parameters reaches 0.664 / 0.671, and text-only XGBoost on MiniLM embeddings reaches 0.439 / 0.444. Other teams trained on four A100 GPUs for 48 to 72 hours or four H100 GPUs for 32 hours. [Challenge report](https://arxiv.org/abs/2509.02969)
- A frozen general-purpose embedding with a linear layer reaches 0.637 / 0.640 on a 48,000-video SnapUGC subset, and metadata alone (title and description length) 0.230 / 0.171. No weights released. [Meta, arXiv 2612.14174](https://arxiv.org/abs/2612.14174)
- The Modular Memorability repository shows only a README with a one-line description: no releases, no weights and no licence. [tekal-ai/modular-memorability](https://github.com/tekal-ai/modular-memorability)

### Inferences

- The fairest "generic engagement" covariate for T1 is one the researcher trains: a linear or small-MLP probe on the same frozen embedding that the taste scores use, fitted on the training split only. The Meta and EasyVQA results put that probe near SROCC 0.64 to 0.66, close to the 2024 baseline. It also keeps the comparison honest: taste scores and baseline see the same features, so any increment comes from the reference set, not from a better encoder.
- A released checkpoint (the baseline `EVQA.pth` or LMM-EVQA) cannot be used as a covariate on SnapUGC videos it was trained on without leakage. It is safe only on the challenge validation videos, or on other datasets as a transfer feature.
- LMM-EVQA needs a GPU with enough memory for a 7B model and a Baidu download, which is awkward outside China. The baseline checkpoint on Google Drive is the practical released option.
- The ceiling for content-only prediction on this label sits near 0.71. Any increment from taste scores should be judged against the gap between a frozen probe (about 0.64) and that ceiling.

### Gaps

- None of the checkpoint links were opened, so their presence on 21 December 2026 is unverified. Memory needs for LMM-EVQA inference are not stated.
- Weights for the IMCL-DAMO, HKUST and EasyVQA entries were not looked for beyond the report.
- Memorability models ("Seeing Eye to AI", WACV 2025, and SemanticMemNet for Memento10k) were found in search only; weight availability is unverified.
- Whether any released predictor was trained with creator-disjoint splits is unknown, since SnapUGC appears to have no creator ids.

## Roughly what compute does scoring each dataset with a CLIP ViT-L/14-class image encoder at 1 frame per second require?

### Takeaway

Encoding is not the bottleneck: the full VQualA set is at most about 7.2 million frames and the ShortVideo set about 14.4 million, each a matter of hours to two days on one rented GPU. Download and decoding dominate (about 145 GB and 3.2 TB), and the Kuaishou and VK logs need no image encoding at all.

### Cited Findings

- VQualA 2025 has 120,651 videos of 5 to 60 seconds. [Challenge report](https://arxiv.org/abs/2509.02969)
- Its training videos are 14 archive parts of 9.77 GB and one of 8.06 GB. [Google Drive folder](https://drive.google.com/drive/folders/134gJflcaQ7Dhg5EUKfLdeXW61fj1fiNo)
- ShortVideo has 153,561 videos totalling 3,998 hours and 3.2 TB. [Shang et al. 2025](https://arxiv.org/abs/2502.05922)
- The winning engagement model reads only the first eight frames per video. [Sun et al. 2025](https://arxiv.org/abs/2508.02516)
- NVIDIA's NV-CLIP service benchmark (FP16, batch 64, 350×197 images, end-to-end API latency; the page does not name the model variant): A10G 105 images per second, L4 92, A100 174, RTX 4090 220, H100 252. [NVIDIA NV-CLIP performance page](https://docs.nvidia.com/nim/nvclip/latest/performance.html)
- CLIP ViT-L/14 at about 85 frames per second on one T4 (batch 4) and about 312 samples per second per A100. Both figures are search-result level; the papers were not opened. [arXiv 2610.03370](https://arxiv.org/abs/2610.03370); [LAION-5B, arXiv 2210.08402](https://arxiv.org/abs/2210.08402)
- KuaiRec, KuaiRand and KuaiSAR release no visual content; VK-LSVD releases a ready 64-dimension embedding. [KuaiRec site](https://kuairec.com/); [KuaiRand site](https://kuairand.com/); [VK-LSVD card](https://huggingface.co/datasets/deepvk/VK-LSVD)

### Inferences

All figures below are arithmetic on the numbers above and exclude download and video decoding.

| Dataset | Frames at 1 fps | T4 (85/s) | RTX 4090 (220/s) | A100 (312/s) |
|---|---|---|---|---|
| VQualA 2025, whole videos (upper bound, 60 s each) | ≤ 7.24M | ≤ 24 h | ≤ 9 h | ≤ 6.5 h |
| VQualA 2025, first 5 seconds only | 0.60M | 2 h | 46 min | 32 min |
| VQualA 2025, 8 frames per video | 0.97M | 3.2 h | 1.2 h | 52 min |
| ShortVideo, whole videos | 14.39M | 47 h | 18 h | 13 h |

- Training-video download for VQualA is 14 × 9.77 + 8.06 = 144.84 GB, before the validation videos.
- ShortVideo's mean video length is about 94 seconds (3,998 hours ÷ 153,561 videos). Sampling 8 to 16 frames per video instead of 1 fps cuts the work to 1.2 to 2.5 million frames, but 3.2 TB still has to be downloaded and decoded.
- Text embedding of KuaiRec's 10,728 captions or KuaiRand-Pure's 7,551 is minutes on a laptop CPU. KuaiRand-27K has 32 million items and would need a GPU and a decision on which items to embed.
- The kNN step (mean cosine to the 5 nearest items in N) is small next to encoding: 120,651 × 768 floats is under 400 MB in float32 and fits an exact numpy search in memory.

### Gaps

- No measured throughput for Apple-silicon (`mps`) was found, so laptop time for the image encoder is not estimated.
- The two CLIP throughput figures come from search snippets, and the NVIDIA figure is for an unnamed model at a small input size; treat all three as order-of-magnitude.
- Video decoding time, which often exceeds encoder time for mp4 at 1 fps, was not sourced.
- The size of the VQualA validation videos, the SnapUGC 2024 archive, TTCC and KuaiRec downloads were not read.
- The actual duration distribution of SnapUGC videos was not read, so the 60-second upper bound overstates the frame count by an unknown factor.

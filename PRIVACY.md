# Privacy notice: the attention corpus

Creative Harness includes a small, continuous research study of what holds attention in short video for different audiences. This notice explains what that study collects about public videos, their creators and the people who take part, why it is allowed, and how to have your data removed. It covers the code in `harness/corpus/` and the data it writes to `corpus/data/`.

This is a non-commercial research project run by one person (GitHub: [dotruru](https://github.com/dotruru)). The study and its corpus are separate from any commercial venture, client work or job-application material, and its findings are published openly. This notice is not legal advice to anyone else running the code.

## What is collected

For each content topic in `corpus/topics.yaml` (food, skincare, fitness and so on), the study runs a few public TikTok searches, newest first, through [Monid](https://monid.ai)'s free endpoints, and then looks at the creators those searches find. It stores:

- **About each video:** the numeric video id (which is also what TikTok's official embed player takes), the caption, the duration, when it was posted, when it was collected, and its public counts (views, likes, comments, shares). Page URLs are not stored, because they contain the creator's handle. Counts are stored again each time they are re-checked (about 1, 3 and 7 days after posting), each with the time it was collected.
- **About each creator:** the handle, the follower, following, post and total-like counts from the public profile, and whether the account is verified. The creator's latest videos are collected the same way as above, to give each creator a baseline.
- **Which search found each video** and when.
- **Links from participants' own feeds.** In the lab part of the study, consenting participants may paste links to public videos they saw in their own feed. Only the video id, the creator (handled as above), the participant's audience segment (for example "food, 18–24"), a batch label and the submission time are kept, in a table separate from the search-collected videos. Participant or Prolific ids, names and any free text are never stored with them.

It does **not** store display names, bios, profile pictures, thumbnails, comments, commenter names, or anything about viewers. It does not download video files. (If a later step downloads videos for analysis, they will stay on local disk only, under the same rules, and be deleted once the computed features are stored.)

Creator handles are stored separately and pseudonymised: every table keys creators by a salted hash, and the handle itself is kept in one local table only because collection needs it to look the creator up again. The salt never leaves the machine.

## No logins, no accounts

Everything is public data that anyone can see without logging in. The study never logs in to any platform, never uses cookies or browser sessions, never uses the researcher's own accounts, and never posts, comments, messages or follows anyone. It does not work around blocks or rate limits; Monid's free tier is used at its published limits (50 calls an hour, 200 a day) and the code enforces them.

## Legal basis

- **Copyright.** Copying a work that you have lawful access to, for computational analysis and solely for non-commercial research, is permitted in the UK by section 29A of the Copyright, Designs and Patents Act 1988, and contract terms cannot override it. The study relies on that exception, so it stays **non-commercial**: it is kept separate from any client, company or paid work, and its findings are published openly.
- **Personal data.** Handles, counts and captions about identifiable creators are personal data under UK GDPR. The lawful basis is legitimate interests (Article 6(1)(f)) for scientific research, with the safeguards of Article 89: only the fields listed above, pseudonymised ids, no attempt to identify anyone, local storage, and deletion when no longer needed. The Data (Use and Access) Act 2025 (s67) confirms that research of this kind counts as scientific research. Writing to every creator individually would be disproportionate (Article 14(5)(b)), so this public notice and the opt-out below take its place.

## No redistribution

The collected data lives in `corpus/data/`, which is gitignored and never committed, published or shared. Video files are never redistributed.

Anything released from the study (tables, figures, papers) contains **video ids only**, never handles, page URLs or captions, together with a pseudonymous creator key, timings, counts, computed features, scores and aggregates (`python -m harness.corpus export`). A TikTok video id still resolves publicly to the video and its creator; releasing the id adds nothing that is not already public, and it lets anyone check the data against the source. When a creator opts out, their videos are deleted and drop out of every later release.

When videos are shown to participants, they are played through TikTok's official embed player (`https://www.tiktok.com/player/v1/<id>`), so TikTok serves each video as its creator published it. The study never re-hosts or streams its own copies. TikTok receives participants' IP address and device data when the player loads, and the consent text says so.

## Faces and identity

Videos are analysed as stimuli, not as people. Face presence, size, position and time on screen may be used as visual features. Faces and voices are **never** used to recognise or identify anyone, to match people across videos, or to infer identity, ethnicity, emotion, age or any other personal trait.

## Retention and deletion

- Counts and metadata are kept for as long as the study runs, and at most 24 months from collection. After that they are deleted or reduced to anonymous aggregates.
- Any downloaded video file is deleted as soon as its features have been computed.
- **Opting out.** If you are a creator and want your data removed, contact the maintainer through the GitHub profile above. Your data is deleted with `python -m harness.corpus forget <handle>`, which removes your creator record, every video and count collected from you, and keeps only the salted hash on an opt-out list so you are never collected again.

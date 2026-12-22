"""Writes docs/results/kuairand-dev.md from the results of pipeline.run.

The numbers come from the results dict. The notes on rules that could not be carried out as
written are fixed text with the measured numbers filled in; each ends in a proposed change for
the owner to approve. Every effect estimate is labelled exploratory.
"""
from __future__ import annotations

FULL_27K = {"viewers": 27_285, "videos": 32_038_725, "random_rows": 1_186_059, "rows": 322_278_385,
            "archive_gb": 9.9, "unpacked_gb": 46.0}


def _n(v, d=3):
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return f"{v:,}"
    return f"{v:,.0f}" if d == 0 else f"{v:.{d}f}"


def _pct(v, d=1):
    return "n/a" if v is None else f"{100 * v:.{d}f}%"


def _ci(ci, d=3):
    if not ci or ci[0] is None or ci[1] is None:
        return "n/a"
    return f"{ci[0]:.{d}f} to {ci[1]:.{d}f}"


def _pf(ok) -> str:
    return "n/a" if ok is None else ("pass" if ok else "**fail**")


def _word(ok) -> str:
    """Pass or fail as a plain word, for places that are already bold."""
    return "Not run" if ok is None else ("Pass" if ok else "Fail")


def _hours(seconds) -> str:
    if seconds is None:
        return "n/a"
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.1f} min"


def _gb(b) -> str:
    return "n/a" if b is None else f"{b / 1e9:.1f} GB"


def _third_line(name: str, t: dict) -> str:
    return (f"| {name} | {_n(t['n'])} | {_n(t['c'], 2)} | {_n(t['c_inside'])} | {_n(t['b_low'])} (p = {_n(t['p_low'])}) "
            f"| {_n(t['b_high'])} (p = {_n(t['p_high'])}) | {t['shape']} | {_n(t['peak'])} |")


def _h2_block(h: dict, title: str) -> list[str]:
    out = [f"**{title}** (exploratory, {_n(h['n'])} rows, nearby exposure = `{h['f_col']}`)", "",
           "| Third of nearby exposure | Rows | Break (SD of step) | Break inside middle 80% | Slope below | Slope above | Shape | Middle peak |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |",
           _third_line("Low", h["low"]), _third_line("High", h["high"]), "",
           f"- Delta (break in high third minus break in low third): {_n(h['delta'], 2)} SD. "
           f"95% interval {_ci(h['delta_ci95'], 2)}; 90% interval {_ci(h['delta_ci90'], 2)} "
           f"({_n(h['n_boot'])} resamples of viewers).",
           f"- Pooled slope of step with the controls: {_n(h['pooled_slope'])} log-odds per SD, 95% interval {_ci(h['pooled_ci95'])}.",
           *([f"- The same slope with nearby exposure also in the model: {_n(h['pooled_slope_with_f'])}, "
              f"95% interval {_ci(h['pooled_with_f_ci95'])} (viewer-clustered)."] if "pooled_slope_with_f" in h else []),
           f"- Reading by the framework's table: **{h['reading']}**" + (f" ({h['direction']})." if h.get("direction") else "."), ""]
    if h.get("valley_seen"):
        out += ["- A valley (down, then up) was found in at least one third. The framework's table has no reading for that.", ""]
    return out


def render(res: dict) -> str:
    c, g0, g1, g2, g3, g4 = res["counts"], res["gate0"], res["gate1"], res["gate2"], res["gate3"], res.get("gate4")
    model, store, tm = res["model"], res["store"], res.get("timings", {})
    chosen = model["chosen"]
    h2 = res.get("h2")
    L: list[str] = []
    add = L.append

    add("# KuaiRand development run")
    add("")
    add("The development run of the first test in [`docs/framework.md`](../framework.md), on the 1,000 viewers of "
        "KuaiRand-1K. KuaiRand-27K was not downloaded or read. This file is written by "
        "`python -m harness.kuairand dev`; do not edit it by hand.")
    add("")
    if res.get("fake"):
        add("> **Fake mode.** This report was produced with HARNESS_FAKE=1 on fixture data and word-hash vectors. "
            "None of its numbers say anything about KuaiRand.")
        add("")
    add("**Every effect estimate below is exploratory.** The development viewers are where choices get made; "
        "nothing here confirms or rejects a hypothesis.")
    add("")
    add(f"Code: `{res.get('commit')}`. Seed {res['seed']}. {_n(res['n_boot'])} bootstrap resamples of viewers.")
    add("")

    # ------------------------------------------------------------ summary
    add("## Summary")
    add("")
    gate_rows = [
        ("0 Data: captions", f"{_pct(g0['caption_coverage'])} of history videos have caption or cover text", "at least 90%", g0["caption_pass"]),
        ("0 Data: screen", f"{_pct(g0['screen']['random_row_share']['mixed'])} of random rows sit in tabs that fit neither screen rule",
         "at most 5%", g0["screen"]["clean"]),
        ("0 Data: viewer ids", "the dataset page says all versions share user and video indices; not checked against 27K", "identifiable", True),
        ("1 Separation", f"rank correlation of step and nearby exposure = {_n(g1['rho'])}", "at most 0.8 in absolute value", g1["pass"]),
        ("2 Coverage", f"fewest rows in any step bin of any third = {_n(g2['min_rows'])}", f"at least {g2['needed']}", g2["pass"]),
        ("3 Placebo", f"{sum(not e['includes_zero'] for e in g3['effects'])} of {len(g3['effects'])} intervals exclude zero with shuffled embeddings",
         "0", g3["pass"]),
    ]
    if g4:
        pd_ = g4["power_by_direction"]
        gate_rows.append(("4 Power", f"a planted 0.5 SD shift is found in {_pct(pd_['shrinks'], 0)} of simulated confirmatory samples when "
                          f"the best step shrinks with nearby exposure and {_pct(pd_['grows'], 0)} when it grows "
                          f"(peak slope {_n(g4['verdict_slope'])} log-odds per SD)", "at least 80% in both directions", g4["pass"]))
        fa = g4["false_alarm"]
        gate_rows.append(("4 Power: false alarms",
                          (f"up to {_pct(fa['worst'], 0)} of samples read movement when the planted peak stays put "
                           f"(measurable only at slope {', '.join(_n(v) for v in fa['slopes_measured'])})" if fa["measurable"]
                           else "not measurable: with no shift planted, no setting found a peak in both thirds often enough"),
                          "at most 10% (this project's line)", g4["rule_valid"]))
    else:
        gate_rows.append(("4 Power", "not run: H2 is not testable with these scores (Gate 1)", "at least 80%", None))
    add("| Gate | Number | Needed | Result |")
    add("| --- | --- | --- | --- |")
    for name, number, needed, ok in gate_rows:
        add(f"| {name} | {number} | {needed} | {_pf(ok)} |")
    add("")
    add(f"- Embedding model chosen: **{chosen}** (`{model['repo']}`), by held-out AUC of the content-only probe.")
    add(f"- Rows analysed: {_n(c['analysed'])} random exposures from {_n(c['viewers_analysed'])} viewers and "
        f"{_n(c['videos_analysed'])} videos. Stay rate {_pct(c['stay_rate'])}.")
    if h2:
        add(f"- H2 (exploratory): {h2['reading']}. No middle peak in either third. Pooled slope of step "
            f"{_n(h2['pooled_slope'])} log-odds per SD" +
            (f", and {_n(h2['pooled_slope_with_f'])} with nearby exposure in the model." if "pooled_slope_with_f" in h2 else "."))
    else:
        add("- H2: not testable with these scores. Gate 1 failed with nearby exposure and with its one allowed replacement.")
    add(f"- H1 (exploratory): own history {'beats' if res['h1']['supported'] else 'does not beat'} another viewer's history "
        f"(held-out log-loss difference {_n(res['h1']['diff_log_loss'], 5)}, 95% interval {_ci(res['h1']['ci95'], 5)}).")
    add(f"- H5 (exploratory): recent similarity coefficient {_n(res['h5']['coef'])}, "
        f"{'negative with an interval that excludes zero' if res['h5']['supported'] else 'not a supported wear-out effect'}.")
    add(f"- H7 (exploratory): the scores {'add' if res['h7']['supported'] else 'do not add'} held-out prediction over the baseline "
        f"(log-loss gain {_n(res['h7']['gain_log_loss'], 5)}, AUC gain {_n(res['h7']['gain_auc'], 4)}).")
    add("")
    failed = [name for name, _, _, ok in gate_rows if ok is False]
    if failed:
        add(f"**Gates that failed: {', '.join(failed)}.** The framework gives a stopping point only for Gate 1 (H2 is dropped) "
            "and a label for Gate 4 (underpowered). For the others it does not say what follows. Read as written, the "
            "confirmatory run should not start until Aru has decided on each failed gate; the notes below propose a change for each.")
    else:
        add("All gates passed.")
    add("")
    sb = res.get("score_between")
    if sb:
        add(f"One thing to know before reading any effect: {_pct(sb['s']['videos'], 0)} of the variance of step lies between videos "
            f"and {_pct(sb['s']['viewers'], 0)} between viewers. With histories this long, step is close to a property of the "
            "video. See Gate 1.")
        add("")

    # ------------------------------------------------------------ data
    add("## Data and drops")
    add("")
    add(f"- Log rows read: {_n(c['log_rows'])} exposures, {_n(c['viewers'])} viewers, {_n(c['videos'])} distinct videos.")
    add(f"- Random-exposure rows: {_n(c['random_rows'])}.")
    add(f"- Dropped because the viewer had already been shown the video: **{_n(c['dropped_seen_before'])}**.")
    add(f"- Dropped because the history held fewer than {c['min_history']} videos: **{_n(c['dropped_short_history'])}**.")
    add(f"- Kept by the framework's two rules: {_n(c['kept'])}.")
    add(f"- Not scorable, a drop the framework does not name: {_n(c['dropped_video_without_text'])} rows whose own video has "
        f"no caption or cover text, and {_n(c['dropped_short_text_history'])} rows with fewer than {c['min_history']} "
        f"history videos that have text.")
    add(f"- Analysed: {_n(c['analysed'])}. Median history: {_n(c['median_depth'], 0)} videos shown, "
        f"{_n(c['median_text_history'], 0)} of them with text.")
    add("")

    # ------------------------------------------------------------ gate 0
    add("## Gate 0: data")
    add("")
    add(f"**Captions: {_word(g0['caption_pass']).lower()}.** {_pct(g0['caption_coverage'])} of the {_n(g0['videos'])} videos in the logs "
        f"have caption or cover text ({_pct(g0['caption_coverage_exposures'])} of exposures; "
        f"{_pct(g0['pool_caption_coverage'])} of the {_n(g0['pool_videos'])} random-pool videos). "
        f"{_pct(g0['videos_in_caption_file'])} have a line in the captions file at all. "
        f"{_n(g0['repaired_caption_rows'])} lines were broken at a comma inside the caption and were repaired "
        f"(see `embed_text.load_captions`).")
    add("")
    add(f"**Screen: {_word(g0['screen']['clean']).lower()}.** The rule was fixed before the data was opened: a tab is full-screen if `is_click` "
        "equals the dataset page's valid-play formula in at least 99% of its rows, and a grid if at most 1% of untapped rows "
        "show play time. " +
        ("The split is clean; the test uses the full-screen tabs " + str(g0["screen"]["tabs_used"]) + "."
         if g0["screen"]["clean"] else
         "No tab that holds random rows meets the full-screen rule, so the split is not clean and, as the framework says, "
         "the test uses the random rows of every tab. See note 3 below."))
    add("")
    add("| Tab | Exposures | Random rows | `is_click` equals valid-play rule | Untapped rows with play time | Reads as |")
    add("| --- | --- | --- | --- | --- | --- |")
    for t in g0["tabs"]:
        add(f"| {t['tab']} | {_n(t['rows'])} | {_n(t['random_rows'])} | {_pct(t['valid_play_agreement'])} | "
            f"{_pct(t['untapped_with_play'])} | {t['screen'].replace('_', '-')} |")
    add("")
    add(f"**Viewer ids: pass on documentation, not verified on data.** The dataset's own figure states that the three versions "
        f"use the same user and video indices ([three-version.png](https://github.com/chongminggao/KuaiRand/blob/main/figs/three-version.png), "
        f"read 22 December 2026). The 1K viewers carry ids {g0['user_id_min']} to {g0['user_id_max']}. One check on data supports "
        f"shared video indices: joined by id, the captions file (indexed for 27K) and the 1K video features give the same "
        f"duration for {_pct(g0['duration_agreement'], 2)} of {_n(g0['duration_compared'])} videos. Whether user ids "
        f"{g0['user_id_min']} to {g0['user_id_max']} in 27K are these same viewers was not checked, because 27K is not opened in the development run.")
    add("")

    # ------------------------------------------------------------ model
    add("## Embedding model")
    add("")
    add(f"Both candidates embedded the {_n(g0['pool_videos'])} pool videos. The probe is a logistic regression from the caption "
        f"vector to staying, with no history, scored on held-out viewers (5 folds split by viewer, {_n(model['rows'])} rows). "
        "The choice never saw step, nearby exposure or recent similarity.")
    add("")
    add("| Model | Held-out AUC, split by viewer (decides) | Best C | AUC, split by creator (check only) |")
    add("| --- | --- | --- | --- |")
    for k in model["auc"]:
        add(f"| {k}{' (chosen)' if k == chosen else ''} | {_n(model['auc'][k], 4)} | {model['best_C'][k]} | "
            f"{_n(model.get('auc_split_by_creator', {}).get(k), 4)} |")
    add("")
    add(f"Checkpoint: `{store.get('repo')}` at revision `{store.get('revision')}`. Text per video: caption, then cover text. "
        f"Cut at {store.get('max_tokens')} tokens ({_pct(store.get('truncated_share_sample'), 2)} of a sample was cut). "
        f"Half precision: {_n(store.get('fp16'))}. Score file SHA-256: `{res.get('score_file_sha256')}`.")
    add("")
    aucs = sorted(model["auc"].values(), reverse=True)
    by_creator = model.get("auc_split_by_creator") or {}
    if len(aucs) > 1:
        flip = by_creator and max(by_creator, key=by_creator.get) != chosen
        add(f"The gap between the two models is {aucs[0] - aucs[1]:.4f} AUC." +
            (" Under the split by creator the order is the other way round, so the choice is close to a coin toss." if flip else ""))
        add("")
    snaps = res.get("model_snapshots") or {}
    if len(snaps) > 1:
        add("The local model cache holds more than one snapshot of the chosen model: " +
            "; ".join(f"`{k[:7]}` ({', '.join(v)})" for k, v in snaps.items()) +
            ". Which weight file the loader used was not checked. The freeze should pin one file by hash.")
        add("")
    add("The split-by-viewer AUC has the same videos on both sides, so part of it is the probe remembering videos. "
        "The split-by-creator column shows what is left for creators the probe has not seen.")
    add("")

    # ------------------------------------------------------------ gates 1-2
    add("## Gate 1: separation")
    add("")
    add(f"**{_word(g1['pass'])}.** Rank correlation between step and nearby exposure over the analysed rows: {_n(g1['rho'])} "
        f"(needed: at most 0.8 in absolute value).")
    if g1.get("fallback"):
        fb = g1["fallback"]
        add("")
        add(f"The one allowed replacement was tried: the share of the 10 most recent history videos whose cosine to the video is at "
            f"least {_n(fb['threshold'])}. Its rank correlation with step is {_n(fb['rho'])}: {_pf(fb['pass'])}. "
            + ("H2 below uses the replacement." if fb["pass"] else
               "**H2 is reported as not testable with these scores.** H1, H5 and H7 go ahead, as the framework says."))
    sc, rc = res.get("score_summary", {}), res.get("score_rank_correlations", {})
    if sc:
        add("")
        add("| Score | Mean | SD | 10th percentile | 90th percentile |")
        add("| --- | --- | --- | --- | --- |")
        for k, label in (("s", "Step"), ("f", "Nearby exposure"), ("r", "Recent similarity")):
            add(f"| {label} | {_n(sc[k]['mean'])} | {_n(sc[k]['sd'])} | {_n(sc[k]['p10'])} | {_n(sc[k]['p90'])} |")
        add("")
        add(f"Rank correlations: step with recent similarity {_n(rc.get('s_r'))}; nearby exposure with recent similarity {_n(rc.get('f_r'))}.")
    if sb:
        add("")
        add("| Score | Share of variance between videos | Share between viewers |")
        add("| --- | --- | --- |")
        for k, label in (("s", "Step"), ("f", "Nearby exposure"), ("r", "Recent similarity")):
            add(f"| {label} | {_pct(sb[k]['videos'])} | {_pct(sb[k]['viewers'])} |")
        add("")
        add("Step is one minus the cosine to the centre of the history. When histories hold thousands of videos their centres "
            "are nearly the same for every viewer, so step mostly measures how unusual the video's caption is overall, not how "
            "far it is from this viewer. This is a description of the scores; no outcome is involved.")
    add("")
    add("## Gate 2: coverage")
    add("")
    add(f"**{_word(g2['pass'])}.** The middle 80% of step is cut into {len(g2['counts']['low'])} equal bins. Each third of nearby exposure "
        f"needs at least {g2['needed']} rows in every bin; the fewest found is {_n(g2['min_rows'])}.")
    add("")
    add("| Third | Rows per step bin, lowest step first |")
    add("| --- | --- |")
    for k in ("low", "middle", "high"):
        add(f"| {k.capitalize()} | {', '.join(_n(v) for v in g2['counts'][k])} |")
    add("")

    # ------------------------------------------------------------ results
    st = res.get("step_by_third")
    if st:
        add("| Third of nearby exposure | Step, 10th percentile (SD) | Median | 90th percentile |")
        add("| --- | --- | --- | --- |")
        for k in ("low", "middle", "high"):
            add(f"| {k.capitalize()} | {_n(st[k]['p10'], 2)} | {_n(st[k]['p50'], 2)} | {_n(st[k]['p90'], 2)} |")
        add("")
        add(f"The gate passes on row counts, but the low and high thirds share only {_n(st['shared_width'], 2)} SD of step between "
            f"their own 10th and 90th percentiles, and their medians are {_n(abs(st['median_gap']), 2)} SD apart. The two-lines test "
            "looks for its break inside each third's own middle 80%, so a peak outside that shared stretch can be found in one "
            "third at most. Gate 4 shows what that does to the H2 rule.")
        add("")
    add("## Exploratory results on the development viewers")
    add("")
    add("### H2: does the best step move with nearby exposure?")
    add("")
    if h2:
        L.extend(_h2_block(h2, "Main run"))
        no_peak = not (h2["low"]["peak"] or h2["high"]["peak"])
        if no_peak and st and h2["delta_ci95"][0] is not None and not (h2["delta_ci95"][0] <= 0 <= h2["delta_ci95"][1]):
            add(f"> **Delta is not evidence of movement here.** Neither third has a peak, yet the two breaks differ by "
                f"{_n(h2['delta'], 2)} SD with an interval that excludes zero. The medians of step in the two thirds differ by "
                f"{_n(st['median_gap'], 2)} SD: the breaks follow where each third's rows are. Had both thirds shown a peak, the "
                f"rule would have read this as a moving step. See note 1.")
            add("")
        elif g4 and g4["rule_valid"] is False:
            add(f"> **Do not lean on this reading.** With outcomes simulated from these same rows, the rule reads movement in up to "
                f"{_pct(g4['false_alarm']['worst'], 0)} of samples when the planted peak does not move (Gate 4). See note 1.")
            add("")
        for i, half in enumerate(res.get("h2_pool_halves") or []):
            add(f"- Pool half {i + 1} (video id hashed), exploratory: {half['reading']}; delta {_n(half['delta'], 2)} SD, "
                f"95% interval {_ci(half['delta_ci95'], 2)}; {_n(half['n'])} rows.")
        wr = res.get("h2_watch_rank")
        if wr:
            add(f"- Secondary outcome (rank of watch ratio among videos of similar length), exploratory: {wr['reading']}; "
                f"pooled slope {_n(wr['pooled_slope'], 4)} per SD, 95% interval {_ci(wr['pooled_ci95'], 4)}.")
        add("")
    else:
        add("Not run. Gate 1 failed twice, so the framework reports H2 as not testable with these scores.")
        add("")
    h1, h5, h7 = res["h1"], res["h5"], res["h7"]
    add("### H1: own history against another viewer's (exploratory)")
    add("")
    add(f"- Held-out log-loss with own history {_n(h1['log_loss_own'], 5)}; with the partner's history {_n(h1['log_loss_other'], 5)}; "
        f"controls alone {_n(h1['log_loss_controls_only'], 5)}.")
    add(f"- Difference (other minus own): {_n(h1['diff_log_loss'], 5)}, 95% interval {_ci(h1['ci95'], 5)}. "
        f"Rule: supported if the interval lies above zero. **{'Supported' if h1['supported'] else 'Not supported'} on the development viewers.**")
    add(f"- AUC {_n(h1['auc_own'], 4)} own, {_n(h1['auc_other'], 4)} other. {_n(h1['n'])} rows; "
        f"{_n(h1['rows_without_partner_scores'])} rows had too little partner history.")
    add("")
    add("### H5: do repeats wear out? (exploratory)")
    add("")
    add(f"- Coefficient of recent similarity, per SD, with step and nearby exposure in the model: {_n(h5['coef'], 4)} log-odds, "
        f"95% interval {_ci(h5['ci95'], 4)}. Rule: supported if negative with an interval that excludes zero. "
        f"**{'Supported' if h5['supported'] else 'Not supported'} on the development viewers.**")
    add(f"- {_n(h5['n'])} rows. {_n(h5['rows_without_session_history'])} rows open a session and have no recent similarity.")
    add("- The second version (similarity to the previous video alone) was not run. See note 2.")
    add("")
    add("### H7: do the scores add to the baseline? (exploratory)")
    add("")
    add(f"- Baseline (controls, seen-creator flag, content-only probe): log-loss {_n(h7['log_loss_base'], 5)}, AUC {_n(h7['auc_base'], 4)}.")
    add(f"- With {', '.join('`' + a + '`' for a in h7['added'])} added: log-loss {_n(h7['log_loss_full'], 5)}, AUC {_n(h7['auc_full'], 4)}.")
    add(f"- Gain in held-out log-loss: {_n(h7['gain_log_loss'], 5)}, 95% interval {_ci(h7['ci95'], 5)}. Gain in AUC: "
        f"{_n(h7['gain_auc'], 4)}, 95% interval {_ci(h7['auc_ci95'], 4)}. Rule: supported if the log-loss interval excludes zero. "
        f"**{'Supported' if h7['supported'] else 'Not supported'} on the development viewers.** {_n(h7['n'])} rows.")
    add("")

    # ------------------------------------------------------------ gate 3
    add("## Gate 3: placebo")
    add("")
    add(f"**{_word(g3['pass'])}.** The caption vectors were dealt out again across videos with a fixed seed, every score was "
        f"recomputed, and the same rules were run ({_n(g3['n'])} rows). The gate needs every 95% interval to include zero.")
    add("")
    add("| Effect with shuffled embeddings | Estimate | 95% interval | Includes zero |")
    add("| --- | --- | --- | --- |")
    for e in g3["effects"]:
        add(f"| {e['effect']} | {_n(e['estimate'], 5)} | {_ci(e['ci95'], 5)} | {_n(e['includes_zero'])} |")
    add("")
    missed = [e for e in g3["effects"] if not e["includes_zero"]]
    add(f"- H2 reading with shuffled embeddings: **{g3.get('h2_reading', 'n/a')}**.")
    for e in missed:
        if e["effect"].startswith("H7") and e["estimate"] < 0:
            add("- The H7 gain misses zero on the negative side: the shuffled scores made held-out prediction slightly worse, "
                "which is what three useless predictors do. It cannot produce false support for H7.")
        elif e["effect"].startswith("H2 slope"):
            add(f"- \"{e['effect']}\" misses zero. One two-lines slope is not a peak (a peak needs both slopes, with opposite "
                "signs), and the placebo reading above is the one that counts for H2. Whether this slope is chance was not "
                "settled; it would take more shuffles.")
        else:
            add(f"- \"{e['effect']}\" misses zero with shuffled embeddings. This is a failure of the placebo in the direction "
                "that could produce false support.")
    pc = g3.get("placebo_rank_correlations")
    if pc:
        add(f"- Shuffling removes meaning but not history length: shuffled nearby exposure still has a rank correlation of "
            f"{_n(pc['f_log_depth'], 2)} with log depth (a longer history holds closer neighbours of any vector) and "
            f"{_n(pc['f_y'], 2)} with staying. Shuffled step has {_n(pc['s_log_depth'], 2)} and {_n(pc['s_y'], 2)}. Log depth is a control.")
    add(f"- With {len(g3['effects'])} intervals at 95%, at least one misses zero by chance in roughly "
        f"{_pct(1 - 0.95 ** len(g3['effects']), 0)} of placebo runs even when nothing is wrong. See note 5.")
    add("")

    # ------------------------------------------------------------ gate 4
    add("## Gate 4: power at the confirmatory size")
    add("")
    if g4:
        add(f"Each simulated sample draws {_n(g4['n_viewers'])} viewers (27,285 minus the 1,000 development viewers) from the "
            f"development viewers with replacement, about {_n(g4['rows_per_sim'])} rows. Outcomes keep the fitted effect of the "
            f"controls and of nearby exposure and gain an inverted V in step, centred on the median step. With a shift of "
            f"-{_n(g4['shift_sd'], 1)} SD the peak sits lower for high nearby exposure than for low (the best step shrinks); with "
            f"+{_n(g4['shift_sd'], 1)} SD it sits higher (the best step grows); with 0 it is in the same place. The framework "
            f"reads either sign as support for one account, so both are tried. {_n(g4['n_sims'])} samples per line.")
        add("")
        add("| Peak slope (log-odds per SD) | Planted shift (SD) | Peak found, low third | Peak found, high third | Both | Reads as movement | Mean delta (SD) | SD of delta |")
        add("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in g4["grid"]:
            add(f"| {_n(r['slope'])} | {r['shift']:+.1f} | {_pct(r.get('peak_low'), 0)} | {_pct(r.get('peak_high'), 0)} | "
                f"{_pct(r['both_peaks'], 0)} | {_pct(r['power'], 0)} | {_n(r['delta_mean'], 2)} | {_n(r['delta_sd'], 3)} |")
        add("")
        pd_ = g4["power_by_direction"]
        add(f"- **Power: {_word(g4['pass']).lower()}.** At the slope seen on the development rows ({_n(g4['verdict_slope'])} log-odds per SD, itself "
            f"exploratory), a planted 0.5 SD shift is found with the right sign in {_pct(pd_['shrinks'], 0)} of samples when the best "
            f"step shrinks with nearby exposure and in {_pct(pd_['grows'], 0)} when it grows. The framework asks for 80%; this "
            f"run requires it in both directions."
            + ("" if g4["pass"] else " **The confirmatory run would be labelled underpowered before it starts.**"))
        fa = g4["false_alarm"]
        if fa["measurable"]:
            add(f"- **False alarms: {_word(g4['rule_valid']).lower()}.** With no shift planted, the rule reads movement in up to "
                f"{_pct(fa['worst'], 0)} of samples (slopes where a peak was found in both thirds in at least 20% of samples: "
                f"{', '.join(_n(v) for v in fa['slopes_measured'])}). A sound rule would do so in about 5%. The \"Mean delta\" column "
                f"of the 0.0 lines shows the bias directly: the planted peaks are in the same place.")
        else:
            add("- **False alarms: not measurable.** With no shift planted, no slope found a peak in both thirds in at least 20% of "
                "samples, so the rule never had the chance to read movement. That is not evidence that the rule is sound.")
        st4 = res.get("step_by_third")
        if st4:
            add(f"- Why the two directions differ: the low third of nearby exposure holds high steps and the high third low steps "
                f"(Gate 2; they share {_n(st4['shared_width'], 2)} SD). A peak that sits higher for the low third lies inside both "
                f"thirds' ranges. A peak that sits higher for the high third lies outside both, and the test cannot place a break there.")
        add("- In the \"reads as movement\" column the interval for delta is delta ± 1.96 × its SD across the simulations of "
            "that line, in place of 1,000 bootstrap resamples inside every simulation. With a planted shift, movement must also "
            "have the planted sign.")
        bc = g4.get("bootstrap_check")
        if bc:
            add(f"- Check with the full rule, bootstrap included ({bc['n_sims']} samples per case, {bc['n_boot']} resamples each; "
                "too few samples for a rate, enough to see whether the shortcut is far off):")
            add("")
            add("| Peak slope | Planted shift (SD) | Readings |")
            add("| --- | --- | --- |")
            for case in bc["cases"]:
                counts: dict = {}
                for r in case["readings"]:
                    counts[r.split(":")[0]] = counts.get(r.split(":")[0], 0) + 1
                add(f"| {_n(case['slope'])} | {case['shift']:+.1f} | " + ", ".join(f"{v} × {k}" for k, v in counts.items()) + " |")
    else:
        add("Not run: H2 is not testable with these scores, so there is no H2 rule to power.")
    add("")

    # ------------------------------------------------------------ notes
    add("## Rules that could not be carried out as written")
    add("")
    add("Nothing below was worked around silently. Each item says what happened in this run and proposes a change to "
        "`docs/framework.md` for Aru to approve.")
    add("")
    st = res.get("step_by_third") or {}
    evidence = []
    if h2 and st:
        evidence.append(f"on the development rows the two breaks differ by {_n(h2['delta'], 2)} SD (95% interval "
                        f"{_ci(h2['delta_ci95'], 2)}) while the two thirds' median steps differ by {_n(st.get('median_gap'), 2)} SD"
                        + (", and neither third has a peak" if not (h2["low"]["peak"] or h2["high"]["peak"]) else ""))
    if g4:
        same = [r for r in g4["grid"] if r["shift"] == 0.0 and r["both_peaks"] >= 0.2]
        if same:
            evidence.append("in Gate 4, with the peak planted in the same place for both thirds, delta averages " +
                            ", ".join(f"{_n(r['delta_mean'], 2)} SD at slope {_n(r['slope'])}" for r in same) +
                            f" and the rule reads movement in up to {_pct(g4['false_alarm']['worst'], 0)} of samples")
        found = [r for r in g4["grid"] if r["shift"] < 0 and r["both_peaks"] >= 0.2]
        if found:
            evidence.append(f"with a shift of {found[0]['shift']:+.1f} SD planted, delta averages " +
                            ", ".join(f"{_n(r['delta_mean'], 2)} SD at slope {_n(r['slope'])}" for r in found) +
                            ", so the break difference overstates the shift")
        by_slope = {}
        for r in g4["grid"]:
            if r["shift"] != 0:
                by_slope.setdefault(r["slope"], {})["shrinks" if r["shift"] < 0 else "grows"] = r["power"]
        evidence.append("a real 0.5 SD shift is found in these shares of samples (best step shrinks / grows): " +
                        ", ".join(f"{_pct(v.get('shrinks'), 0)} / {_pct(v.get('grows'), 0)} at slope {_n(k)}" for k, v in by_slope.items()))
    add(f"1. **H2 compares break points, and break points follow the data, not the peak.** The two-lines break is chosen to "
        f"give the weaker line more rows. Its author writes that it \"conveys no interpretable meaning on its own\" and is not "
        f"the point where the sign switches ([Simonsohn 2018](https://journals.sagepub.com/doi/full/10.1177/2515245918805755), "
        f"excerpts read; [his blog post](https://datacolada.org/62), read in full). Step and nearby exposure are correlated here "
        f"({_n(g1['rho'])}), so the low and high thirds hold different steps and their breaks differ wherever the peak is. "
        + ("Measured: " + "; ".join(evidence) + ". " if evidence else "")
        + "The rule was run as written and its reading is above. *Proposed change:* estimate the shift in one model on all rows, "
        "two lines whose break is `c0 + d × nearby exposure`, with the interval for `d` from the bootstrap over viewers; keep "
        "the two-lines test only for whether a peak exists. The replacement should pass this same simulation, in both "
        "directions and with no shift, before the freeze. A second option is to define step so that it varies within a video "
        "across viewers (see the variance table in Gate 1), which is a change to the scores and a larger decision.")
    add(f"2. **\"The previous video\" is not in the data.** `time_ms` is a request time shared by a batch of videos (median batch "
        f"{_n(g0['median_batch'], 0)}; {_pct(g0['same_ms_share_random_rows'])} of random rows share their millisecond with other "
        f"videos). Order inside a batch is unknown. Recent similarity `r` was computed from the 5 most recent videos with an "
        f"earlier timestamp in the same session, so videos in the row's own batch never count. The H5 version with the "
        f"previous video alone was not run. *Proposed change:* define `r` as written here, and replace \"the previous video\" "
        f"by \"the videos of the previous batch\" or drop that version from this test.")
    t1 = next((t for t in g0["tabs"] if t["random_rows"] == max(x["random_rows"] for x in g0["tabs"])), None)
    add(f"3. **The screen check could not use the documented `is_click` rule.** The tab with most random rows (tab "
        f"{t1['tab'] if t1 else 'n/a'}) matches the valid-play formula in only {_pct(t1['valid_play_agreement']) if t1 else 'n/a'} "
        f"of rows, so no tab passed the full-screen rule. The table in Gate 0 shows a cleaner signal: untapped rows have play "
        f"time almost always or almost never. *Proposed change:* call a tab full-screen when at least 90% of its untapped rows "
        f"show play time and a grid when at most 5% do, and use the full-screen tabs. "
        f"{_pct(g0['zero_play_share_of_history'])} of history exposures have zero play time (mostly grid covers); the framework "
        f"should also say whether a cover that was shown but never played belongs in history.")
    add("4. **Gate 1's replacement needs a distance the framework does not give.** Used here: the cosine that 75% of "
        "(row, recent video) pairs fall below, set from the embeddings alone. *Proposed change:* write that rule, or another, "
        "into Gate 1.")
    add(f"5. **Gate 3 does not say which effects count, and fails easily as written.** This run took {len(g3['effects'])} intervals: "
        "the four two-lines slopes, the pooled slope, and the H5, H7 and H1 effects. Two things follow. A single two-lines slope "
        "is not a claim the framework makes, and the H7 rule (\"the interval excludes zero\") passes on a loss as well as a gain. "
        "*Proposed change:* judge the placebo on the readings (no peak, no supported H1, H5 or H7), write H7 as \"the interval "
        "lies above zero\", and repeat the shuffle 20 times so that chance misses can be counted. One shuffle costs about "
        f"{_hours(tm.get(f'scores-{chosen}-placebo'))} of scoring on this laptop.")
    add("6. **Gate 4 does not say how steep the planted peak is, or which way the shift goes.** Used here: the mean absolute "
        "two-lines slope on the development rows beside a grid of slopes, and both directions, with the gate read on the "
        "weaker one. *Proposed change:* fix the slope in the framework, for example the smallest effect worth acting on, and "
        "say that both directions must reach 80%.")
    add("7. **The H2 table has no line for a valley or for thirds that disagree in direction.** When no third has a peak, this "
        "run reads the pooled slope of step. *Proposed change:* add \"valley\" and \"mixed\" readings.")
    add(f"8. **The video control is thin on 1,000 viewers.** Each pool video has about 6 development rows, so \"the video's stay "
        f"rate among other viewers\" is a mean of about 5 outcomes ({_n(c['video_rate_missing'])} analysed rows had no other "
        f"viewer and took the overall rate). On 27K it is a mean of about 150. Development estimates carry more noise from "
        f"this control than confirmatory ones will.")
    add("9. **Licence.** The Zenodo records list CC BY 4.0; the dataset's GitHub repository lists CC BY-SA 4.0. The framework "
        "says CC BY-SA 4.0. Worth one line there.")
    if not g0["caption_pass"]:
        add(f"10. **Caption coverage is under the gate.** {_pct(g0['caption_coverage'])} of history videos have text; the gate asks "
            f"for 90%. The rest have an empty caption and no cover text, so they are left out of every history "
            f"(median history: {_n(c['median_text_history'], 0)} of {_n(c['median_depth'], 0)} videos kept). The framework does not "
            "say what a failed data gate leads to. *Options for Aru:* accept it as a stated limit; or fill the gap from another "
            "field of the dataset, which would be a new embedding input and has to be chosen before the freeze. Nothing was "
            "changed in this run.")
    add("")
    add("## Choices the framework does not specify")
    add("")
    add("Used in this run; each can still be changed before the freeze.")
    add("")
    add("- History: distinct videos with an earlier timestamp, standard and random logs merged. Scores use those with text; the "
        f"{c['min_history']}-video minimum is applied to all videos shown and again to videos with text.")
    add("- Slopes in the two-lines test count as significant on a viewer-clustered two-sided p below 0.05. Delta, H1, H5 and H7 "
        "use percentile intervals from the bootstrap over viewers.")
    add("- The two-lines smoother is a natural cubic spline with 5 knots; one interrupted regression is fitted per break. "
        "\"Middle 80% of the step range\" is the 10th to 90th percentile of step over all analysed rows.")
    add("- H1: each viewer's partner is the other viewer nearest in total distinct videos shown (ties by seed). The partner's "
        "history is cut at the same moment and never includes the row's own video. Both models are controls + step + nearby exposure.")
    add("- H7 adds step, nearby exposure and recent similarity as plain terms. The probe score is built so that no model sees "
        "its own viewers.")
    add("- The probe's strength C comes from the grid 0.1, 1, 10 by the same held-out AUC, per model.")
    add("- Controls: leave-one-out stay rates over all random rows; where a viewer or video has no other row, the overall rate.")
    add("")

    # ------------------------------------------------------------ cost
    add("## What the run took")
    add("")
    total = sum(v for v in tm.values() if isinstance(v, (int, float)))
    add("| Step | Time |")
    add("| --- | --- |")
    labels = [("download", "Download data and models (from file times)"), ("read_logs", "Read and index logs"),
              ("captions", "Filter the captions file"), (f"embed_pool_bge-m3", "Embed pool videos, bge-m3"),
              (f"embed_pool_e5-large", "Embed pool videos, e5-large"), ("model_choice", "Probe for model choice"),
              ("embed_all", f"Embed all history captions with {chosen}"),
              (f"scores-{chosen}-own", "Score rows, own history"), (f"scores-{chosen}-partner", "Score rows, partner history"),
              (f"scores-{chosen}-placebo", "Score rows, shuffled embeddings"),
              (f"scores-{chosen}-placebo_partner", "Score rows, shuffled, partner history"),
              ("h2", "H2 with bootstrap"), ("h1", "H1"), ("h5", "H5"), ("h7", "H7"), ("gate3", "Gate 3"), ("gate4", "Gate 4 simulation"),
              ("gate4_check", "Gate 4 full-rule check")]
    for key, label in labels:
        if key in tm:
            add(f"| {label} | {_hours(tm[key])} |")
    add(f"| **All steps** | **{_hours(total)}** |")
    add("")
    disk = res.get("disk", {})
    add(f"Disk: {_gb(disk.get('raw_bytes'))} of downloaded data, {_gb(disk.get('cache_bytes'))} of caches "
        f"(embeddings {_gb(store.get('bytes'))}), {_gb(disk.get('models_bytes'))} of model weights. "
        f"Machine: one Apple-silicon laptop, device `{store.get('device')}`, {res.get('scoring', {}).get('n_jobs')} worker processes.")
    add("")
    add("## What the 27K run would cost")
    add("")
    add("An estimate from the numbers above. Nothing was prepared for it.")
    add("")
    texts, videos, secs = store.get("texts") or 0, store.get("videos") or 0, store.get("embed_seconds") or 0
    if texts and secs and videos and not res.get("fake"):
        rate = texts / secs
        new_videos = FULL_27K["videos"] - c["videos"]
        new_texts = new_videos * texts / max(c["videos"], 1)
        all_texts = FULL_27K["videos"] * texts / max(c["videos"], 1)
        vec_gb = all_texts * store["dim"] * 2 / 1e9
        conf_rows = FULL_27K["random_rows"] - c["random_rows"]
        per_pass = res.get("scoring", {}).get("seconds_per_pass")
        add(f"- **Embedding.** {_n(new_videos)} more videos, about {new_texts / 1e6:.1f} million distinct texts at the measured "
            f"{rate:.0f} texts per second: about **{new_texts / rate / 3600:.0f} hours** on this laptop. The scout's figure for a "
            f"rented RTX 4090 (about 3,000 texts per second at $0.89 an hour) would make that about 3 hours and under $5; that "
            f"figure is an extrapolation and was not measured.")
        add(f"- **Disk.** {FULL_27K['unpacked_gb']:.0f} GB of data unpacked ({FULL_27K['archive_gb']} GB to download) plus about "
            f"{vec_gb:.0f} GB of vectors at {store['dim']} half-precision numbers per text: about "
            f"**{FULL_27K['unpacked_gb'] + vec_gb:.0f} GB**. This laptop had 107 GB free before the development run, so the "
            f"confirmatory run needs an external disk or a rented machine.")
        if per_pass:
            add(f"- **Scoring.** {_n(conf_rows)} random rows against {per_pass / max(res['scoring']['rows'], 1) * 1000:.0f} ms per row "
                f"here: about {per_pass * conf_rows / max(res['scoring']['rows'], 1) / 3600:.1f} hours per pass with "
                f"{res['scoring']['n_jobs']} processes; two passes are needed (own and partner history).")
        if "h2" in tm:
            add(f"- **Statistics.** The bootstrap grows with rows: H2 took {_hours(tm['h2'])} here and would take about "
                f"{_hours(tm['h2'] * conf_rows / max(c['analysed'], 1))} there.")
        add(f"- **Memory.** The loader holds all logs in memory. {_n(FULL_27K['rows'])} exposures would need about "
            f"{FULL_27K['rows'] * 8 * 8 / 1e9:.0f} GB that way, more than this laptop has; the confirmatory loader has to read "
            f"viewer by viewer. That is not built.")
    else:
        add("- Not estimated in fake mode or before the embedding has run.")
    add("")
    add("## Reproduce")
    add("")
    add("```bash")
    add(".venv/bin/python -m harness.kuairand fetch   # only after the owner approves the downloads")
    add(".venv/bin/python -m harness.kuairand dev")
    add("```")
    add("")
    return "\n".join(L)

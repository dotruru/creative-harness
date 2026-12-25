"""Writes docs/results/segmm-dev.md from the results of pipeline.run.

Same layout as the KuaiRand report, whose helpers and gate sections it uses. Every estimate is
labelled descriptive: the recommender chose every row of SegMM, so nothing here is causal.
"""
from __future__ import annotations

from harness.kuairand.report import (_ci, _gb, _h2_block, _hours, _n, _pct, _peak_words, _pf, _word, gate3_lines,
                                     gate4_lines)

LABEL = "descriptive"


def _sup(flag) -> str:
    return "n/a" if flag is None else ("supported" if flag else "not supported")


def _side_by_side(res: dict) -> list[str]:
    cap = res.get("caption_run")
    c, g1, g2, g3, g4, h2, h1, h5, h7 = (res["counts"], res["gate1"], res["gate2"], res["gate3"], res.get("gate4"),
                                         res.get("h2"), res["h1"], res["h5"], res["h7"])
    L = ["## The picture run next to the caption run", ""]
    if not cap:
        L += ["The saved results of the KuaiRand caption run were not found on this machine, so the caption column is empty. "
              "Its report is [`kuairand-dev.md`](kuairand-dev.md).", ""]
        cap = {}
    else:
        L += [f"Caption column: the saved results of the KuaiRand development run (code `{cap.get('commit')}`), as reported in "
              "[`kuairand-dev.md`](kuairand-dev.md). Its estimates are exploratory; the picture column's are descriptive.", ""]
    cc, ch2, ch1, ch5, ch7 = (cap.get("counts") or {}, cap.get("h2") or {}, cap.get("h1") or {}, cap.get("h5") or {},
                              cap.get("h7") or {})
    cg4 = cap.get("gate4") or {}
    power = lambda g: ("n/a" if not g or not g.get("power_by_direction") else
                       f"{_pct(g['power_by_direction'].get('shrinks'), 0)} and {_pct(g['power_by_direction'].get('grows'), 0)}: {_pf(g.get('pass'))}")
    between = lambda r: _pct(((r.get("score_between") or {}).get("s") or {}).get("videos"))
    rows = [
        ("Dataset", "KuaiRand-1K, 1,000 development viewers", "SegMM, development viewers"),
        ("Who chose the tested videos", "A uniform random draw", "The recommender, for every row"),
        ("Content vector", "Caption and cover text, bge-m3", "Frames, CLIP vision features shipped with the dataset, centred"),
        ("Viewers analysed", _n(cc.get("viewers_analysed")), _n(c["viewers_analysed"])),
        ("Rows analysed", _n(cc.get("analysed")), _n(c["analysed"])),
        ("Stay rate of analysed rows", _pct(cc.get("stay_rate")), _pct(c["stay_rate"])),
        ("Median videos shown before a row", _n(cc.get("median_depth"), 0), _n(c["median_depth"], 0)),
        ("Content-only probe, held-out AUC", _n(cap.get("probe_auc_in_table"), 4), _n(res.get("probe_auc_in_table"), 4)),
        ("Share of step's variance between videos", between(cap), between(res)),
        ("Gate 1: rank correlation of step and nearby exposure", f"{_n((cap.get('gate1') or {}).get('rho'))}: {_pf((cap.get('gate1') or {}).get('pass'))}",
         f"{_n(g1['rho'])}: {_pf(g1['pass'])}"),
        ("Gate 2: coverage", _pf((cap.get("gate2") or {}).get("pass")), _pf(g2["pass"])),
        ("Gate 3: placebo", _pf((cap.get("gate3") or {}).get("pass")), _pf(g3["pass"] if g3["n_shuffles"] else None)),
        ("Gate 4: planted shift read as movement (shrinks and grows)", power(cg4), power(g4)),
        ("H2 reading", ch2.get("reading") or "n/a", h2["reading"] if h2 else "not testable"),
        ("H2: pooled slope of step, log-odds per SD", f"{_n(ch2.get('pooled_slope'))} ({_ci(ch2.get('pooled_ci95'))})",
         f"{_n(h2['pooled_slope'])} ({_ci(h2['pooled_ci95'])})" if h2 else "n/a"),
        ("H2: the same slope with nearby exposure in the model", _n(ch2.get("pooled_slope_with_f")),
         _n(h2.get("pooled_slope_with_f")) if h2 else "n/a"),
        ("H1: log-loss, other history minus own", f"{_n(ch1.get('diff_log_loss'), 5)} ({_ci(ch1.get('ci95'), 5)}): {_sup(ch1.get('supported'))}",
         f"{_n(h1['diff_log_loss'], 5)} ({_ci(h1['ci95'], 5)}): {_sup(h1['supported'])}"),
        ("H5: coefficient of recent similarity", f"{_n(ch5.get('coef'), 4)} ({_ci(ch5.get('ci95'), 4)}): {_sup(ch5.get('supported'))}",
         f"{_n(h5['coef'], 4)} ({_ci(h5['ci95'], 4)}): {_sup(h5['supported'])}"),
        ("H7: gain in held-out log-loss", f"{_n(ch7.get('gain_log_loss'), 5)} ({_ci(ch7.get('ci95'), 5)}): {_sup(ch7.get('supported'))}",
         f"{_n(h7['gain_log_loss'], 5)} ({_ci(h7['ci95'], 5)}): {_sup(h7['supported'])}"),
    ]
    L += ["| | Caption run (KuaiRand) | Picture run (SegMM) |", "| --- | --- | --- |"]
    L += [f"| {a} | {b} | {d} |" for a, b, d in rows]
    L += ["", "Brackets hold 95% intervals. H7's baseline has a seen-creator flag in the caption run and none in the picture run.", "",
          "**A difference between the two columns cannot be put down to pictures.** The runs differ in viewers, videos, dates, "
          "who chose the videos, stay rate and history length as well as in the content vector. No public dataset found has "
          "captions and frames for the same rows.", ""]
    return L


def render(res: dict) -> str:
    c, g0, g1, g2, g3, g4 = res["counts"], res["gate0"], res["gate1"], res["gate2"], res["gate3"], res.get("gate4")
    lg, split, vec, fr, tm = res["log"], res["split"], res["vectors"], res["freeze"], res.get("timings", {})
    st = vec["store"]
    h2, h1, h5, h7 = res.get("h2"), res["h1"], res["h5"], res["h7"]
    L: list[str] = []
    add = L.append

    add("# SegMM picture run, development viewers")
    add("")
    add("The first test of [`docs/framework.md`](../framework.md) run on pictures: the SegMM log from Kuaishou, with the CLIP "
        "vectors of video frames that ship with it. The design and every choice are in the framework's section \"The same test "
        "on pictures: SegMM\". This file is written by `python -m harness.segmm dev` (`report` writes it again from the saved "
        "results); do not edit it by hand.")
    add("")
    if res.get("fake"):
        add("> **Fake mode.** This report was produced with HARNESS_FAKE=1 on fixture data. None of its numbers say anything about SegMM.")
        add("")
    add("**Every estimate below is descriptive.** The recommender chose every video in this log. A recommender shows people "
        "videos near what they already watch and expects them to stay, so a link between the scores and staying can come from "
        "the recommender alone. Nothing here confirms or rejects a hypothesis, and nothing here is causal.")
    add("")
    add(f"Code: `{res.get('commit')}`. Seed {res['seed']}. {_n(res['n_boot'])} bootstrap resamples of viewers. "
        f"{_n(split['development'])} development viewers; the other {_n(split['held_out'])} are held out and not analysed.")
    add("")

    # ------------------------------------------------------------ summary
    add("## Summary")
    add("")
    worst = max(g3["hits"], key=g3["hits"].get) if g3.get("hits") else None
    gate_rows = [
        ("0 Data: vectors", f"{_pct(g0['vector_coverage'])} of videos in the log have a vector", f"at least {_pct(g0['needed'], 0)}",
         g0["vector_pass"], "stated as a limit; videos without a vector are left out of histories"),
        ("0 Data: screen", "the log has no screen field", "a clean split", "not run", "stated as a limit"),
        ("1 Separation", f"rank correlation of step and nearby exposure = {_n(g1['rho'])}", "at most 0.8 in absolute value",
         g1["pass"], "one replacement for nearby exposure, then H2 is not testable"),
        ("2 Coverage", f"fewest rows in any step bin of any third = {_n(g2['min_rows'])}", f"at least {g2['needed']}", g2["pass"],
         "H2 is not testable with these scores"),
        ("3 Placebo", (f"most non-null readings for one rule: {g3['hits'][worst]} of {g3['n_shuffles']} shuffles ({worst})"
                       if worst else "no shuffle was run"),
         f"at most {g3['allowed']} of {g3['n_shuffles']} for each rule", g3["pass"] if g3["n_shuffles"] else None,
         "no later run starts until the cause is found"),
    ]
    if g4:
        pd_, fa = g4["power_by_direction"], g4["false_alarm"]
        gate_rows.append(("4 Power", f"a planted 0.5 SD shift is read as movement in {_pct(pd_['shrinks'], 0)} of simulated samples "
                          f"of {_n(g4['n_viewers'])} viewers when the best step shrinks with nearby exposure and "
                          f"{_pct(pd_['grows'], 0)} when it grows (peak slope {_n(g4['verdict_slope'], 2)} log-odds per SD)",
                          "at least 80% in both directions", g4["pass"],
                          "a run on the held-out viewers is labelled underpowered, and the movement part of H2 is not testable"))
        gate_rows.append(("4 Power: false alarms", f"{_pct(fa['rate'], 0)} of samples read movement when the planted peak stays put" +
                          ("" if fa["measurable"] else "; not a measure of the rule, because it found a peak in both thirds too rarely"),
                          f"at most {_pct(fa['max'], 0)}", g4["rule_valid"], "the rule is not used; the movement part of H2 is not testable"))
    else:
        gate_rows.append(("4 Power", "not run: H2 is not testable with these scores (Gate 1)", "at least 80%", None, ""))
    add("| Gate | Number | Needed | Result | What a failure leads to |")
    add("| --- | --- | --- | --- | --- |")
    for name, number, needed, ok, follows in gate_rows:
        add(f"| {name} | {number} | {needed} | {ok if isinstance(ok, str) else _pf(ok)} | {follows} |")
    add("")
    add(f"- Rows analysed: {_n(c['analysed'])} from {_n(c['viewers_analysed'])} viewers and {_n(c['videos_analysed'])} videos. "
        f"Stay rate {_pct(c['stay_rate'])}.")
    if h2:
        add(f"- H2 ({LABEL}): {h2['reading']}. {_peak_words(h2)} Pooled slope of step {_n(h2['pooled_slope'])} log-odds per SD" +
            (f", and {_n(h2['pooled_slope_with_f'])} with nearby exposure in the model." if "pooled_slope_with_f" in h2 else ".") +
            (" The rule for whether the best step moves did not pass Gate 4, so that part of H2 is not testable with these scores."
             if g4 and not g4["pass"] else ""))
    else:
        add("- H2: not testable with these scores. Gate 1 failed with nearby exposure and with its one allowed replacement.")
    add(f"- H1 ({LABEL}): own history {'beats' if h1['supported'] else 'does not beat'} another viewer's history "
        f"(held-out log-loss difference {_n(h1['diff_log_loss'], 5)}, 95% interval {_ci(h1['ci95'], 5)}). The recommender picks "
        "videos near a viewer's own history, so this can hold with no taste effect at all.")
    add(f"- H5 ({LABEL}): recent similarity coefficient {_n(h5['coef'])}, "
        f"{'negative with an interval that excludes zero' if h5['supported'] else 'not a supported wear-out effect'}.")
    add(f"- H7 ({LABEL}): the scores {'add' if h7['supported'] else 'do not add'} held-out prediction over the baseline "
        f"(log-loss gain {_n(h7['gain_log_loss'], 5)}, AUC gain {_n(h7['gain_auc'], 4)}).")
    add("")
    failed = [(n_, f_) for n_, _, _, ok, f_ in gate_rows if ok is False]
    add("**Gates that failed: " + ", ".join(n_ for n_, _ in failed) + ".** What follows from each, by the framework: " +
        "; ".join(f"{n_}: {f_}" for n_, f_ in failed) + "." if failed else "No gate that could be run failed.")
    add("")

    L.extend(_side_by_side(res))

    # ------------------------------------------------------------ data
    add("## Data and drops")
    add("")
    add(f"- Log: {_n(lg['rows'])} rows, {_n(lg['viewers'])} viewers, {_n(lg['videos'])} videos, {_n(lg['days'], 2)} days. "
        f"Videos last {_n(lg['duration_ms_min'] / 1000, 1)} to {_n(lg['duration_ms_max'] / 1000, 0)} seconds.")
    add(f"- {_pct(lg['stay_share'])} of all rows play 3 seconds or more. No row has zero play time "
        f"(the shortest is {_n(lg['min_play_ms'])} ms; rows with zero: {_n(lg['zero_play_rows'])}). "
        f"{_pct(lg['share_play_longer_than_video'])} of rows play longer than the video lasts.")
    add(f"- {_pct(lg['share_rows_in_shared_batch'])} of rows share their `time_ms` with another row of the same viewer "
        f"(median batch {_n(lg['median_batch'], 0)}). {_n(lg['sessions'])} sessions; a viewer has a median of "
        f"{_n(lg['sessions_per_viewer_median'], 0)}.")
    add(f"- {_pct(lg['share_videos_one_viewer'])} of videos were shown to one viewer only. Share of rows whose video has rows "
        "from other viewers: " + ", ".join(f"at least {m}: {_pct(v)}" for m, v in lg["share_rows_by_other_viewers"].items()) + ".")
    add(f"- Rows of the {_n(split['development'])} development viewers: {_n(c['rows'])}. Rows of held-out viewers, not analysed: "
        f"{_n(c['rows_held_out_viewers'])}.")
    add(f"- Dropped because the viewer had already been shown the video: **{_n(c['dropped_seen_before'])}**.")
    add(f"- Dropped because the history held fewer than {c['min_history']} videos: **{_n(c['dropped_short_history'])}**.")
    add(f"- Dropped because the row's own video has no vector: **{_n(c['dropped_video_without_vector'])}**.")
    add(f"- Dropped because fewer than {c['min_history']} history videos have a vector: **{_n(c['dropped_short_vector_history'])}**.")
    add(f"- Left out of the main analysis because fewer than {c['min_other_viewer_rows']} rows of the video belong to other viewers: "
        f"**{_n(c['dropped_few_other_viewers'])}** of {_n(c['scored'])} scored rows.")
    add(f"- Analysed: {_n(c['analysed'])}. Median history: {_n(c['median_depth'], 0)} videos shown, "
        f"{_n(c['median_vector_history'], 0)} of them with a vector. The video control rests on a median of "
        f"{_n(c['median_other_viewer_rows'], 0)} rows from other viewers.")
    add(f"- Stay rate: {_pct(c['stay_rate'])} of analysed rows, {_pct(c['stay_rate_scored'])} of all scored rows.")
    add("")

    # ------------------------------------------------------------ gate 0
    add("## Gate 0: data")
    add("")
    add(f"**Vectors: {_word(g0['vector_pass']).lower()}.** {_pct(g0['vector_coverage'])} of the {_n(g0['videos'])} videos in the log "
        f"have a vector ({_pct(g0['vector_coverage_exposures'])} of rows)." +
        ("" if g0["vector_pass"] else " By the framework this is a stated limit: videos without a vector are left out of every "
         "history when scores are computed, and still count towards depth."))
    add("")
    add("**Screen: not run.** The log has no screen or tab field, so the full-screen feed cannot be told from the grid.")
    add("")
    add(f"**Viewers.** The development viewers are {split['rule']}. The rule reads the viewer id and nothing else.")
    add("")

    # ------------------------------------------------------------ vectors
    add("## Video vectors")
    add("")
    spv = st.get("segments_per_video") or {}
    add(f"The dataset ships one vector per segment: one frame every 5 seconds, CLIP ViT-L/14-336, the last layer averaged over "
        f"the image patches. A video's vector is the {st['pooling']}. No model was run here.")
    add("")
    add(f"- Feature files: {_n(st['lines'])} lines in {len(st['parts'])} files; the index names {_n(st['segments'])} segments of "
        f"{_n(st['photos_in_index'])} videos. Lines the index does not name: {_n(st['lines_without_photo'])}. "
        f"Segments with a value that is not a number: {_n(st['segments_not_finite'])}.")
    add(f"- Videos in the log: {_n(st['photos_asked'])}; without a vector: {_n(st['photos_without_vector'])}. Segments per video: "
        f"median {_n(spv.get('median'), 0)}, mean {_n(spv.get('mean'), 1)}, from {_n(spv.get('min'))} to {_n(spv.get('max'))}.")
    pc = vec["pair_cosine"]
    if pc.get("centred") and pc.get("as_shipped"):
        add(f"- Cosine of two random videos, as shipped: mean {_n(pc['as_shipped']['mean'])} "
            f"(1st to 99th percentile {_n(pc['as_shipped']['p01'])} to {_n(pc['as_shipped']['p99'])}). The direction every video "
            f"shares is {_pct(vec['as_shipped']['shared_direction_norm'], 0)} of a vector's length. Centred: mean "
            f"{_n(pc['centred']['mean'])} ({_n(pc['centred']['p01'])} to {_n(pc['centred']['p99'])}). These use the vectors alone.")
    pr = vec.get("probe") or {}
    add(f"- Content-only probe (logistic regression from the video vector to staying, no history, 5 folds split by viewer): "
        f"held-out AUC {_n(pr.get('auc'), 4)} at C = {pr.get('best_C')}; {_n(res.get('probe_auc_in_table'), 4)} as used in the H7 baseline.")
    add("")

    # ------------------------------------------------------------ gates 1-2
    add("## Gate 1: separation")
    add("")
    add(f"**{_word(g1['pass'])}.** Rank correlation between step and nearby exposure over the analysed rows: {_n(g1['rho'])} "
        "(needed: at most 0.8 in absolute value).")
    if g1.get("fallback"):
        fb = g1["fallback"]
        add("")
        add(f"The one allowed replacement was tried: the share of the 10 most recent history videos whose cosine to the video is at "
            f"least {_n(fb['threshold'])}. Its rank correlation with step is {_n(fb['rho'])}: {_pf(fb['pass'])}. "
            + ("H2 below uses the replacement." if fb["pass"] else
               "**H2 is reported as not testable with these scores.** H1, H5 and H7 go ahead, as the framework says."))
    sc, rc, sb = res.get("score_summary", {}), res.get("score_rank_correlations", {}), res.get("score_between")
    if sc:
        add("")
        add("| Score | Mean | SD | 10th percentile | 90th percentile | Share of variance between videos | Between viewers |")
        add("| --- | --- | --- | --- | --- | --- | --- |")
        for k, label in (("s", "Step"), ("f", "Nearby exposure"), ("r", "Recent similarity")):
            add(f"| {label} | {_n(sc[k]['mean'])} | {_n(sc[k]['sd'])} | {_n(sc[k]['p10'])} | {_n(sc[k]['p90'])} | "
                f"{_pct(sb[k]['videos']) if sb else 'n/a'} | {_pct(sb[k]['viewers']) if sb else 'n/a'} |")
        add("")
        add(f"Rank correlations: step with recent similarity {_n(rc.get('s_r'))}; nearby exposure with recent similarity "
            f"{_n(rc.get('f_r'))}; step with the video's stay rate among other viewers {_n(rc.get('s_video_rate'))}; step with "
            f"log depth {_n(rc.get('s_log_depth'))}.")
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
    sbt = res.get("step_by_third")
    if sbt:
        add(f"The low and high thirds share {_n(sbt['shared_width'], 2)} SD of step between their own 10th and 90th percentiles, and "
            f"their medians are {_n(abs(sbt['median_gap']), 2)} SD apart.")
        add("")

    # ------------------------------------------------------------ results
    add("## Descriptive results on the development viewers")
    add("")
    add("### H2: does the best step move with nearby exposure?")
    add("")
    if h2:
        L.extend(_h2_block(h2, "Main run", LABEL))
        if g4 and not g4["pass"]:
            add("The rule for movement (both thirds have a peak, and delta's interval excludes zero) did not pass Gate 4. By the "
                "framework the movement part of H2 is not testable with these scores; delta above is shown for the record.")
            add("")
        for i, half in enumerate(res.get("h2_pool_halves") or []):
            add(f"- Videos split in half by hashed id, half {i + 1} ({LABEL}): {half['reading']}; delta {_n(half['delta'], 2)} SD, "
                f"95% interval {_ci(half['delta_ci95'], 2)}; {_n(half['n'])} rows.")
        wr = res.get("h2_watch_rank")
        if wr:
            add(f"- Secondary outcome (rank of watch ratio among videos of similar length), {LABEL}: {wr['reading']}; "
                f"pooled slope {_n(wr['pooled_slope'], 4)} per SD, 95% interval {_ci(wr['pooled_ci95'], 4)}.")
        add("")
    else:
        add("Not run. Gate 1 failed twice, so the framework reports H2 as not testable with these scores.")
        add("")
    add(f"### H1: own history against another viewer's ({LABEL})")
    add("")
    add(f"- Held-out log-loss with own history {_n(h1['log_loss_own'], 5)}; with the partner's history {_n(h1['log_loss_other'], 5)}; "
        f"controls alone {_n(h1['log_loss_controls_only'], 5)}.")
    add(f"- Difference (other minus own): {_n(h1['diff_log_loss'], 5)}, 95% interval {_ci(h1['ci95'], 5)}. "
        f"Rule: supported if the interval lies above zero. **{'Supported' if h1['supported'] else 'Not supported'} by the rule on the "
        "development viewers.** The rule cannot tell taste from the recommender's choice here.")
    add(f"- AUC {_n(h1['auc_own'], 4)} own, {_n(h1['auc_other'], 4)} other. {_n(h1['n'])} rows; "
        f"{_n(h1['rows_without_partner_scores'])} rows had too little partner history.")
    add("")
    add(f"### H5: do repeats wear out? ({LABEL})")
    add("")
    add(f"- Coefficient of recent similarity, per SD, with step and nearby exposure in the model: {_n(h5['coef'], 4)} log-odds, "
        f"95% interval {_ci(h5['ci95'], 4)}. Rule: supported if negative with an interval that excludes zero. "
        f"**{'Supported' if h5['supported'] else 'Not supported'} by the rule on the development viewers.**")
    add(f"- {_n(h5['n'])} rows. {_n(h5['rows_without_session_history'])} rows open a session and have no recent similarity.")
    add("")
    add(f"### H7: do the scores add to the baseline? ({LABEL})")
    add("")
    add(f"- Baseline (controls and the content-only probe; the data has no creator id, so no seen-creator flag): "
        f"log-loss {_n(h7['log_loss_base'], 5)}, AUC {_n(h7['auc_base'], 4)}.")
    add(f"- With {', '.join('`' + a + '`' for a in h7['added'])} added: log-loss {_n(h7['log_loss_full'], 5)}, AUC {_n(h7['auc_full'], 4)}.")
    add(f"- Gain in held-out log-loss: {_n(h7['gain_log_loss'], 5)}, 95% interval {_ci(h7['ci95'], 5)}. Gain in AUC: "
        f"{_n(h7['gain_auc'], 4)}, 95% interval {_ci(h7['auc_ci95'], 4)}. Rule: supported if the log-loss interval lies above zero. "
        f"**{'Supported' if h7['supported'] else 'Not supported'} by the rule on the development viewers.** {_n(h7['n'])} rows.")
    add("")

    # ------------------------------------------------------------ checks
    add("## The same rules on other cuts of the data")
    add("")
    add(f"These four cuts were fixed in the framework before any score met an outcome. All are {LABEL}. Brackets hold 95% intervals.")
    add("")
    add("| Cut | Rows | Stay rate | Step against nearby exposure | H2 reading | H2 pooled slope of step | H1 difference in log-loss | H5 coefficient of `r` | H7 gain in log-loss |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    mark = lambda v, flag: v + (" **(supported)**" if flag else "")
    main_line = (f"| **Main: centred vectors, at least {c['min_other_viewer_rows']} rows from other viewers** | {_n(c['analysed'])} | "
                 f"{_pct(c['stay_rate'])} | {_n(g1['rho'])} | {(h2['reading'].split(':')[0] if h2 else 'not testable')} | "
                 + (f"{_n(h2['pooled_slope'], 4)} ({_ci(h2['pooled_ci95'], 4)})" if h2 else "n/a") + " | "
                 + mark(f"{_n(h1['diff_log_loss'], 5)} ({_ci(h1['ci95'], 5)})", h1["supported"]) + " | "
                 + mark(f"{_n(h5['coef'], 4)} ({_ci(h5['ci95'], 4)})", h5["supported"]) + " | "
                 + mark(f"{_n(h7['gain_log_loss'], 5)} ({_ci(h7['ci95'], 5)})", h7["supported"]) + " |")
    add(main_line)
    for chk in (res.get("checks") or {}).values():
        r = chk["readings"]
        add(f"| {chk['label'][0].upper() + chk['label'][1:]} | {_n(chk['rows'])} | {_pct(chk['stay_rate'])} | {_n(chk['gate1_rho'])} | "
            f"{r['h2_reading'].split(':')[0]} | {_n(r['h2_pooled_slope'], 4)} ({_ci(r['h2_pooled_ci95'], 4)}) | "
            + mark(f"{_n(r.get('h1_diff'), 5)} ({_ci(r.get('h1_ci95'), 5)})", r.get("h1_supported")) + " | "
            + mark(f"{_n(r['h5_coef'], 4)} ({_ci(r['h5_ci95'], 4)})", r["h5_supported"]) + " | "
            + mark(f"{_n(r['h7_gain'], 5)} ({_ci(r['h7_ci95'], 5)})", r["h7_supported"]) + " |")
    add("")

    # ------------------------------------------------------------ gates 3-4
    L.extend(gate3_lines(g3, "video vectors"))
    L.extend(gate4_lines(g4, res.get("step_by_third"), f"the size of the held-out set of {_n(split['held_out'])} viewers",
                         next_run="a run on the held-out viewers", at="the size of the held-out viewers"))

    # ------------------------------------------------------------ limits
    add("## What this run cannot show")
    add("")
    add("- **Cause.** The recommender chose every video. A link between a score and staying can come from the recommender's own "
        "model of the viewer. H1 is the most exposed: a recommender picks videos near the viewer's own history.")
    add("- **Pictures against captions.** See the table near the top: the two runs differ in far more than the content vector.")
    add("- **Sound and words.** One frame every 5 seconds carries no audio and no caption.")
    add(f"- **A viewer's past.** The log holds {_n(lg['days'], 2)} days. The median analysed row has {_n(c['median_depth'], 0)} "
        "earlier videos; in the caption run it had 7,786.")
    add(f"- **Most videos.** The main analysis keeps videos that at least {c['min_other_viewer_rows'] + 1} viewers were shown: "
        f"{_n(c['videos_analysed'])} of {_n(lg['videos'])}. Those are the videos the recommender showed most.")
    add(f"- **What viewers share about a video.** The video control is a stay rate from a median of "
        f"{_n(c['median_other_viewer_rows'], 0)} other viewers' rows. It is noisy, so part of a video's general pull is still in "
        "every estimate.")
    add("- **The first seconds.** A video shorter than 10 seconds has one or two frames. Staying 3 seconds is decided before the second.")
    add("- **The screen.** Full-screen feed and grid cannot be told apart.")
    add("- **The held-out viewers.** They are not analysed here.")
    add("")

    # ------------------------------------------------------------ freeze
    add("## Freeze")
    add("")
    add(f"Written at {fr.get('written_utc')} (UTC), before any score was joined to `playing_time`. Freezes on file: "
        f"{_n(fr.get('freezes_on_file'))}" + (" (more than one means the scores changed after an earlier freeze)."
                                              if (fr.get("freezes_on_file") or 1) > 1 else "."))
    add("")
    add(f"- Code: `{fr.get('commit')}`. Row set `{fr.get('row_set')}`. Development viewers: {_n(fr.get('development_viewers'))}, "
        f"SHA-256 of the id list `{fr.get('development_viewers_sha256')}`.")
    add(f"- Score file SHA-256: `{fr.get('score_file_sha256')}`. Partner-history score file: `{fr.get('partner_score_file_sha256')}`.")
    add(f"- Index file SHA-256: `{fr.get('index_sha256')}`.")
    for p in fr.get("parts") or []:
        add(f"- `{p['name']}`: {_n(p['rows'])} lines, {_n(p['bytes'])} bytes, SHA-256 `{p['sha256']}`.")
    add(f"- Video vector: {fr.get('pooling')}.")
    add("")

    # ------------------------------------------------------------ cost
    add("## What the run took")
    add("")
    tag = res.get("scoring", {}).get("row_set", "")
    group = lambda prefix: sum(v for k, v in tm.items() if k.startswith(prefix) and isinstance(v, (int, float)))
    lines = [("Read and index the log", tm.get("read_log")), ("Pool segment vectors, centred and as shipped", tm.get("pool_vectors")),
             ("Score rows, own history", tm.get(f"scores-centred-own-{tag}")),
             ("Score rows, partner history", tm.get(f"scores-centred-partner-{tag}")),
             ("Score rows with vectors as shipped", group("scores-asshipped")),
             (f"Score rows for {g3['n_shuffles']} placebo shuffles", group("scores-placebo")),
             ("Probes", group("probe-")), ("H2 with bootstrap", tm.get("h2")), ("H1", tm.get("h1")), ("H5", tm.get("h5")),
             ("H7", tm.get("h7")), ("The four fixed checks", group("check_")), ("The rules on the placebo shuffles", group("readings-placebo")),
             ("Gate 4 simulation", tm.get("gate4")), ("Gate 4 full-rule check", tm.get("gate4_check"))]
    add("| Step | Time |")
    add("| --- | --- |")
    total = 0.0
    for label, v in lines:
        if v:
            total += v
            add(f"| {label} | {_hours(v)} |")
    add(f"| **All steps** | **{_hours(total)}** |")
    add("")
    disk = res.get("disk", {})
    add(f"Disk: {_gb(disk.get('raw_bytes'))} of downloaded data, {_gb(disk.get('cache_bytes'))} of caches "
        f"(video vectors {_gb(st.get('bytes'))}). {res.get('scoring', {}).get('n_jobs')} worker processes.")
    add("")
    add("## Reproduce")
    add("")
    add("```bash")
    add(".venv/bin/python -m harness.segmm status   # which input files are present and whole")
    add(".venv/bin/python -m harness.segmm dev --check-sims 4")
    add("```")
    add("")
    return "\n".join(L)

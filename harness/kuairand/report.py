"""Writes docs/results/kuairand-dev.md from the results of pipeline.run.

The numbers come from the results dict. The rules are those of docs/framework.md as amended on
22 December 2026 (changes 1 to 12). Each gate is reported with what a failure leads to. Every
effect estimate is labelled exploratory.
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


def _h2_block(h: dict, title: str, label: str = "exploratory") -> list[str]:
    mv = h.get("move") or {}
    out = [f"**{title}** ({label}, {_n(h['n'])} rows, nearby exposure = `{h['f_col']}`)", "",
           "Does a peak exist? The two-lines test in the low and the high third:", "",
           "| Third of nearby exposure | Rows | Break (SD of step) | Break inside middle 80% | Slope below | Slope above | Shape | Middle peak |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |",
           _third_line("Low", h["low"]), _third_line("High", h["high"]), ""]
    if mv:
        out += ["Does it move? One model on all rows, two lines in step whose break is `c0 + d × nearby exposure`:", "",
                f"- `c0` = {_n(mv['c0'], 2)} SD of step, `d` = {_n(mv['d'])} SD of step per SD of nearby exposure "
                f"(viewer-clustered error {_n(mv['se_d'])}). Slope below the break {_n(mv['b_low'])} (p = {_n(mv['p_low'])}), "
                f"above it {_n(mv['b_high'])} (p = {_n(mv['p_high'])}).",
                f"- Delta = `d` × {_n(mv['gap'], 2)} (the gap in mean nearby exposure between the high and low thirds) = "
                f"**{_n(h['delta'], 2)} SD of step**. " +
                (f"95% interval {_ci(h['delta_ci95'], 2)}; 90% interval {_ci(h['delta_ci90'], 2)} ({_n(h['n_boot'])} resamples of viewers). "
                 if mv.get("bootstrapped") else "No bootstrap was run for it, because no reading depends on it here. ") +
                f"Interval from the model's own error: {_ci(mv['delta_wald_ci95'], 2)}.",
                *(["- The 95% interval ends at the limit of the search (`d` between -3 and 3, which is ±"
                   f"{_n(3 * abs(mv['gap']), 1)} SD here): in at least 2.5% of resamples at each end the break's slope ran to the "
                   "limit. With no peak in the rows there is nothing to pin the break down, so this interval carries no information."]
                  if mv.get("bootstrapped") and h["delta_ci95"][0] is not None
                  and max(abs(h["delta_ci95"][0]), abs(h["delta_ci95"][1])) >= 0.95 * 3 * abs(mv["gap"]) else []),
                "- The model has " + ("a rising then falling slope, each significant." if mv.get("peak") else
                                      "no rising then falling pair of significant slopes, so its break is not the place of a peak "
                                      "and delta says nothing about a best step here.")]
    out += [f"- For the record, the old quantity (break of the high third minus break of the low third): {_n(h.get('break_gap'), 2)} SD. "
            "It follows where each third's rows are and is no longer part of the rule.",
            f"- Pooled slope of step with the controls: {_n(h['pooled_slope'])} log-odds per SD, 95% interval {_ci(h['pooled_ci95'])}.",
            *([f"- The same slope with nearby exposure also in the model: {_n(h['pooled_slope_with_f'])}, "
               f"95% interval {_ci(h['pooled_with_f_ci95'])} (viewer-clustered)."] if "pooled_slope_with_f" in h else []),
            f"- Reading by the framework's table: **{h['reading']}**" + (f" ({h['direction']})." if h.get("direction") else "."), ""]
    return out


def gate3_lines(g3: dict, vectors: str = "caption vectors") -> list[str]:
    """The placebo section, shared by every run that uses gates.gate3. `vectors` names what was shuffled."""
    L: list[str] = []
    add = L.append
    add("## Gate 3: placebo")
    add("")
    n_sh = g3["n_shuffles"]
    add(f"**{_word(g3['pass'] if n_sh else None)}.** The {vectors} were dealt out again across videos {n_sh} times, each with its own fixed "
        f"seed. Every score was recomputed and the four rules were run on each shuffle. The gate is judged on readings: each rule "
        f"may come out non-null in at most {g3['allowed']} of the {n_sh} shuffles."
        + ("" if n_sh == g3["needed_shuffles"] else f" **The framework asks for {g3['needed_shuffles']} shuffles; this run made {n_sh}.**"))
    add("")
    add("| Rule | Non-null readings | Allowed | Result |")
    add("| --- | --- | --- | --- |")
    for rule, hits in (g3.get("hits") or {}).items():
        add(f"| {rule} | {hits} of {n_sh} | {g3['allowed']} | {_pf(hits <= g3['allowed'])} |")
    add("")
    add("| Shuffle | H2 reading | H2 pooled slope of step | H1 difference in log-loss | H5 coefficient of `r` | H7 gain in log-loss |")
    add("| --- | --- | --- | --- | --- | --- |")
    mark = lambda v, flag: v + (" **(supported)**" if flag else "")
    for i, r in enumerate(g3["shuffles"]):
        add(f"| {i + 1} | {r['h2_reading'].split(':')[0]} | {_n(r['h2_pooled_slope'], 4)} ({_ci(r['h2_pooled_ci95'], 4)}) | "
            + mark(f"{_n(r.get('h1_diff'), 5)} ({_ci(r.get('h1_ci95'), 5)})", r.get("h1_supported")) + " | "
            + mark(f"{_n(r['h5_coef'], 4)} ({_ci(r['h5_ci95'], 4)})", r["h5_supported"]) + " | "
            + mark(f"{_n(r['h7_gain'], 5)} ({_ci(r['h7_ci95'], 5)})", r["h7_supported"]) + " |")
    add("")
    add("- Brackets hold 95% intervals from the bootstrap over viewers. A rule wrong 5% of the time by chance exceeds "
        f"{g3['allowed']} of {n_sh} in at most 2% of gates.")
    losses = sum(1 for r in g3["shuffles"] if r["h7_ci95"][1] is not None and r["h7_ci95"][1] < 0)
    if losses:
        add(f"- In {losses} of {n_sh} shuffles the H7 interval lies below zero: the shuffled scores made held-out prediction "
            "slightly worse, which is what useless predictors do. A loss is not support for H7.")
    pc = g3.get("placebo_rank_correlations")
    if pc:
        add(f"- Shuffling removes meaning but not history length: in the first shuffle, nearby exposure still has a rank "
            f"correlation of {_n(pc['f_log_depth'], 2)} with log depth (a longer history holds closer neighbours of any vector) and "
            f"{_n(pc['f_y'], 2)} with staying. Shuffled step has {_n(pc['s_log_depth'], 2)} and {_n(pc['s_y'], 2)}. Log depth is a control.")
    add("")
    return L


def gate4_lines(g4: dict | None, step_by_third: dict | None, size_note: str, next_run: str = "the confirmatory run",
                at: str = "the confirmatory size") -> list[str]:
    """The power section, shared by every run that uses gates.gate4. `size_note` says where the number of
    simulated viewers comes from; `next_run` names the run the gate speaks for, and `at` its size."""
    L: list[str] = []
    add = L.append
    add(f"## Gate 4: power at {at}")
    add("")
    if g4:
        pd_, md_, fa = g4["power_by_direction"], g4.get("moved_by_direction", {}), g4["false_alarm"]
        vs = g4["verdict_slope"]
        add(f"Each simulated sample draws {_n(g4['n_viewers'])} viewers ({size_note}) from the "
            f"development viewers with replacement, about {_n(g4['rows_per_sim'])} rows. Outcomes keep the fitted effect of the "
            f"controls and of nearby exposure and gain an inverted V in step. Its break is a line in nearby exposure through the "
            f"median step: with a shift of -{_n(g4['shift_sd'], 1)} SD the break sits that much lower in the high third than in the "
            f"low third on average (the best step shrinks); with +{_n(g4['shift_sd'], 1)} SD it sits higher (the best step grows); "
            f"with 0 it is in the same place. {_n(g4['n_sims'])} samples per line. The gate is read at a slope of "
            f"{_n(vs, 2)} log-odds per SD, the framework's number.")
        add("")
        add("The rule reads movement when both thirds have a peak and the interval for delta excludes zero. The table gives the "
            "two parts and the rule.")
        add("")
        add("| Peak slope | Planted shift (SD) | Peak found, low third | Peak found, high third | Both | Delta's interval excludes zero | **Rule reads movement** | Mean delta (SD) | SD of delta | Mean model error |")
        add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in g4["grid"]:
            add(f"| {_n(r['slope'], 2)} | {r['shift']:+.1f} | {_pct(r.get('peak_low'), 0)} | {_pct(r.get('peak_high'), 0)} | "
                f"{_pct(r['both_peaks'], 0)} | {_pct(r.get('moved'), 0)} | **{_pct(r['power'], 0)}** | {_n(r['delta_mean'], 2)} | "
                f"{_n(r['delta_sd'], 3)} | {_n(r.get('delta_se_mean'), 3)} |")
        add("")
        add(f"- **Power: {_word(g4['pass']).lower()}.** At a slope of {_n(vs, 2)}, a planted 0.5 SD shift is read as movement with the "
            f"right sign in {_pct(pd_['shrinks'], 0)} of samples when the best step shrinks with nearby exposure and in "
            f"{_pct(pd_['grows'], 0)} when it grows. The framework asks for 80% in both directions."
            + ("" if g4["pass"] else f" **{next_run[0].upper() + next_run[1:]} is labelled underpowered before it starts.** The framework also "
               "says the one-model step replaces the old comparison only if it passes this gate. It has not passed, so "
               "**the movement part of H2 is not testable with these scores as the rule stands.** Whether a peak exists is "
               "still reported, and H1, H5 and H7 go ahead."))
        add(f"- **False alarms: {'not measurable' if g4['rule_valid'] is None else _word(g4['rule_valid']).lower()}.** With no shift "
            f"planted, the rule reads movement in {_pct(fa['rate'], 0)} of samples at a slope of {_n(vs, 2)}"
            + (f" (highest at any slope: {_pct(fa['worst'], 0)}). " if fa.get("worst") is not None else ". ")
            + ("The line is " + _pct(fa["max"], 0) + "." if fa["measurable"] else
               "The rule found a peak in both thirds in under 20% of those samples, so it had little chance to read movement. "
               "That is not evidence that the rule is sound.")
            + (" **The rule is not used: the movement part of H2 is not testable with these scores.**" if g4["rule_valid"] is False else ""))
        if md_:
            add(f"- **The two parts, read apart.** Delta's interval alone excludes zero with the right sign in "
                f"{_pct(md_.get('shrinks'), 0)} of samples (shrinks) and {_pct(md_.get('grows'), 0)} (grows) at a slope of {_n(vs, 2)}, "
                f"and in {_pct(fa.get('moved'), 0)} when nothing moves (highest at any slope: {_pct(fa.get('moved_worst'), 0)}; a sound "
                "interval gives about 5%). \"Mean delta\" should be -0.5, 0 and +0.5 on the three kinds of line.")
        st4 = step_by_third
        if st4:
            add(f"- Why a peak is hard to find in both thirds: the low third of nearby exposure holds high steps and the high third "
                f"low steps (Gate 2; they share {_n(st4['shared_width'], 2)} SD). When the best step grows with nearby exposure, each "
                "third's peak lies towards the edge of its own rows or beyond it.")
        add("- In this table the interval for delta is delta ± 1.96 × the model's own viewer-clustered error, in place of 1,000 "
            "bootstrap resamples inside every simulation. \"SD of delta\" beside \"Mean model error\" shows how close that error "
            "is to the spread actually seen. With a planted shift, movement must also have the planted sign.")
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
                add(f"| {_n(case['slope'], 2)} | {case['shift']:+.1f} | " + ", ".join(f"{v} × {k}" for k, v in counts.items()) + " |")
    else:
        add("Not run: H2 is not testable with these scores, so there is no H2 rule to power.")
    add("")
    return L


def _peak_words(h: dict) -> str:
    lo, hi = h["low"]["peak"], h["high"]["peak"]
    return ("A middle peak in both thirds." if lo and hi else "A middle peak in one third only." if lo or hi
            else "No middle peak in either third.")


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
        "`python -m harness.kuairand dev` (`report` writes it again from the saved results); do not edit it by hand.")
    add("")
    add("The rules are those of the framework as amended on 22 December 2026 (its changes 1 to 12). The first version of "
        "this report, at commit `f8f4c7a`, ran the rules as first written and is what the amendments answer.")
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
    scr = g0["screen"]
    worst_rule = max(g3["hits"], key=g3["hits"].get) if g3.get("hits") else None
    gate_rows = [
        ("0 Data: captions", f"{_pct(g0['caption_coverage'])} of history videos have caption or cover text", "at least 90%",
         g0["caption_pass"], "stated as a limit; videos without text are left out of histories"),
        ("0 Data: screen", f"{_pct(scr['random_row_share']['mixed'])} of random rows sit in tabs that fit neither screen",
         "at most 5%", scr["clean"], "the random rows of every tab are used, stated as a limit"),
        ("0 Data: viewer ids", "the dataset page says all versions share user ids; not checked against 27K", "identifiable", "not verified",
         "checked on the user-features file when 27K is first opened"),
        ("1 Separation", f"rank correlation of step and nearby exposure = {_n(g1['rho'])}", "at most 0.8 in absolute value",
         g1["pass"], "one replacement for nearby exposure, then H2 is not testable"),
        ("2 Coverage", f"fewest rows in any step bin of any third = {_n(g2['min_rows'])}", f"at least {g2['needed']}", g2["pass"],
         "H2 is not testable with these scores"),
        ("3 Placebo", (f"most non-null readings for one rule: {g3['hits'][worst_rule]} of {g3['n_shuffles']} shuffles ({worst_rule})"
                       if worst_rule else "no shuffle was run"),
         f"at most {g3['allowed']} of {g3['n_shuffles']} for each rule", g3["pass"] if g3["n_shuffles"] else None,
         "the confirmatory run does not start until the cause is found"),
    ]
    if g4:
        pd_ = g4["power_by_direction"]
        fa = g4["false_alarm"]
        gate_rows.append(("4 Power", f"a planted 0.5 SD shift is read as movement in {_pct(pd_['shrinks'], 0)} of simulated confirmatory "
                          f"samples when the best step shrinks with nearby exposure and {_pct(pd_['grows'], 0)} when it grows "
                          f"(peak slope {_n(g4['verdict_slope'], 2)} log-odds per SD)", "at least 80% in both directions", g4["pass"],
                          "the confirmatory run is labelled underpowered before it starts, and the movement part of H2 is "
                          "not testable with these scores"))
        gate_rows.append(("4 Power: false alarms",
                          f"{_pct(fa['rate'], 0)} of samples read movement when the planted peak stays put" +
                          ("" if fa["measurable"] else "; not a measure of the rule, because it found a peak in both thirds too rarely"),
                          f"at most {_pct(fa['max'], 0)}", g4["rule_valid"],
                          "the rule is not used; the movement part of H2 is not testable"))
    else:
        gate_rows.append(("4 Power", "not run: H2 is not testable with these scores (Gate 1)", "at least 80%", None, ""))
    add("| Gate | Number | Needed | Result | What a failure leads to |")
    add("| --- | --- | --- | --- | --- |")
    for name, number, needed, ok, follows in gate_rows:
        add(f"| {name} | {number} | {needed} | {ok if isinstance(ok, str) else _pf(ok)} | {follows} |")
    add("")
    add(f"- Embedding model chosen: **{chosen}** (`{model['repo']}`), by held-out AUC of the content-only probe.")
    add(f"- Rows analysed: {_n(c['analysed'])} random exposures from {_n(c['viewers_analysed'])} viewers and "
        f"{_n(c['videos_analysed'])} videos. Stay rate {_pct(c['stay_rate'])}.")
    if h2:
        add(f"- H2 (exploratory): {h2['reading']}. {_peak_words(h2)} Pooled slope of step "
            f"{_n(h2['pooled_slope'])} log-odds per SD" +
            (f", and {_n(h2['pooled_slope_with_f'])} with nearby exposure in the model." if "pooled_slope_with_f" in h2 else ".") +
            (" The rule for whether the best step moves did not pass Gate 4, so that part of H2 is not testable with these scores."
             if g4 and not g4["pass"] else ""))
    else:
        add("- H2: not testable with these scores. Gate 1 failed with nearby exposure and with its one allowed replacement.")
    add(f"- H1 (exploratory): own history {'beats' if res['h1']['supported'] else 'does not beat'} another viewer's history "
        f"(held-out log-loss difference {_n(res['h1']['diff_log_loss'], 5)}, 95% interval {_ci(res['h1']['ci95'], 5)}).")
    add(f"- H5 (exploratory): recent similarity coefficient {_n(res['h5']['coef'])}, "
        f"{'negative with an interval that excludes zero' if res['h5']['supported'] else 'not a supported wear-out effect'}.")
    add(f"- H7 (exploratory): the scores {'add' if res['h7']['supported'] else 'do not add'} held-out prediction over the baseline "
        f"(log-loss gain {_n(res['h7']['gain_log_loss'], 5)}, AUC gain {_n(res['h7']['gain_auc'], 4)}).")
    add("")
    failed = [(name, follows) for name, _, _, ok, follows in gate_rows if ok is False]
    if failed:
        add("**Gates that failed: " + ", ".join(n for n, _ in failed) + ".** What follows from each, by the framework: " +
            "; ".join(f"{n}: {f}" for n, f in failed) + ".")
    else:
        add("No gate failed.")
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
    add(f"- Random-exposure rows on every screen: {_n(c.get('random_rows_all_screens', c['random_rows']))}.")
    add(f"- Left out because their tab is not a full-screen feed: **{_n(c.get('dropped_other_screen', 0))}**. "
        f"Random rows on the screens used: {_n(c['random_rows'])}.")
    add(f"- Dropped because the viewer had already been shown the video: **{_n(c['dropped_seen_before'])}**.")
    add(f"- Dropped because the history held fewer than {c['min_history']} videos: **{_n(c['dropped_short_history'])}**.")
    add(f"- Dropped because the row's own video has no caption and no cover text: **{_n(c['dropped_video_without_text'])}**.")
    add(f"- Dropped because fewer than {c['min_history']} history videos have text: **{_n(c['dropped_short_text_history'])}**.")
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
        f"(see `embed_text.load_captions`)."
        + ("" if g0["caption_pass"] else " By the framework this is a stated limit: videos without text are left out of every "
           "history when scores are computed, and still count towards depth."))
    add("")
    add(f"**Screen: {_word(scr['clean']).lower()}.** A tab is full-screen when at least 90% of its untapped rows (`is_click` = 0) show "
        "play time, and a grid when at most 5% do. This rule was set after the first run, from the tab table of the development "
        "viewers; it uses play time per tab and no score. " +
        (f"The split is clean, so the test uses the random rows of the full-screen tabs: {', '.join(str(t) for t in scr['tabs_used'])}."
         if scr["clean"] else
         "The split is not clean, so the test uses the random rows of every tab, as the framework says."))
    add("")
    add("| Tab | Exposures | Random rows | Untapped rows with play time | Reads as | `is_click` equals the page's valid-play rule |")
    add("| --- | --- | --- | --- | --- | --- |")
    for t in g0["tabs"]:
        add(f"| {t['tab']} | {_n(t['rows'])} | {_n(t['random_rows'])} | {_pct(t['untapped_with_play'])} | "
            f"{t['screen'].replace('_', '-')} | {_pct(t['valid_play_agreement'])} |")
    add("")
    add(f"History is not restricted by screen: {_pct(g0['zero_play_share_of_history'])} of history exposures have zero play time, "
        "mostly covers in the grid, and they count as shown (framework, open decision D).")
    add("")
    add(f"**Viewer ids: not verified on data.** The dataset's own figure states that the three versions "
        f"use the same user and video indices ([three-version.png](https://github.com/chongminggao/KuaiRand/blob/main/figs/three-version.png), "
        f"read 22 December 2026). The 1K viewers carry ids {g0['user_id_min']} to {g0['user_id_max']}. One check on data supports "
        f"shared video indices: joined by id, the captions file (indexed for 27K) and the 1K video features give the same "
        f"duration for {_pct(g0['duration_agreement'], 2)} of {_n(g0['duration_compared'])} videos. Whether user ids "
        f"{g0['user_id_min']} to {g0['user_id_max']} in 27K are these same viewers is checked on the user-features file when 27K is "
        "first opened, before any log is read. 27K is not opened in the development run.")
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
    w = model.get("weights")
    if w:
        add(f"Weight file, pinned in the loader: `{w['file']}` of revision `{w['revision'][:7]}`, {_n(w['bytes'])} bytes, "
            f"SHA-256 `{w['sha256']}`.")
        for o in model.get("other_weight_files") or []:
            add(f"The local cache also holds `{o['file']}` in snapshot `{o['revision'][:7]}` (SHA-256 `{o['sha256']}`). It holds "
                + ("exactly the same tensors as the pinned file" if o["same_tensors"] else "**different tensors from the pinned file**")
                + ". The embeddings in this run were made before the loader was pinned, when it could have read either file.")
        add("")
    aucs = sorted(model["auc"].values(), reverse=True)
    by_creator = model.get("auc_split_by_creator") or {}
    if len(aucs) > 1:
        flip = by_creator and max(by_creator, key=by_creator.get) != chosen
        add(f"The gap between the two models is {aucs[0] - aucs[1]:.4f} AUC." +
            (" Under the split by creator the order is the other way round, so the choice is close to a coin toss." if flip else ""))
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
    st = res.get("step_by_third")
    if st:
        add("| Third of nearby exposure | Step, 10th percentile (SD) | Median | 90th percentile |")
        add("| --- | --- | --- | --- |")
        for k in ("low", "middle", "high"):
            add(f"| {k.capitalize()} | {_n(st[k]['p10'], 2)} | {_n(st[k]['p50'], 2)} | {_n(st[k]['p90'], 2)} |")
        add("")
        add(f"The low and high thirds share {_n(st['shared_width'], 2)} SD of step between their own 10th and 90th percentiles, and "
            f"their medians are {_n(abs(st['median_gap']), 2)} SD apart. The two-lines test looks for a peak inside each third's "
            "own rows, so a peak that lies outside a third's range cannot be found in that third. Gate 4 shows what that does "
            "to the H2 rule.")
        add("")

    # ------------------------------------------------------------ results
    add("## Exploratory results on the development viewers")
    add("")
    add("### H2: does the best step move with nearby exposure?")
    add("")
    if h2:
        L.extend(_h2_block(h2, "Main run"))
        if g4 and not g4["pass"]:
            add("The rule for movement (both thirds have a peak, and delta's interval excludes zero) did not pass Gate 4. By the "
                "framework the movement part of H2 is not testable with these scores; delta above is shown for the record.")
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
    add(f"- Recent similarity uses the 5 most recent videos with an earlier request time in the same session: "
        f"{_pct(g0['same_ms_share_random_rows'])} of random rows share their request time with other videos (median batch "
        f"{_n(g0['median_batch'], 0)}), and the order inside a batch is not recorded. The version with the previous video alone "
        "is not run on this dataset.")
    add("")
    add("### H7: do the scores add to the baseline? (exploratory)")
    add("")
    add(f"- Baseline (controls, seen-creator flag, content-only probe): log-loss {_n(h7['log_loss_base'], 5)}, AUC {_n(h7['auc_base'], 4)}.")
    add(f"- With {', '.join('`' + a + '`' for a in h7['added'])} added: log-loss {_n(h7['log_loss_full'], 5)}, AUC {_n(h7['auc_full'], 4)}.")
    add(f"- Gain in held-out log-loss: {_n(h7['gain_log_loss'], 5)}, 95% interval {_ci(h7['ci95'], 5)}. Gain in AUC: "
        f"{_n(h7['gain_auc'], 4)}, 95% interval {_ci(h7['auc_ci95'], 4)}. Rule: supported if the log-loss interval lies above zero. "
        f"**{'Supported' if h7['supported'] else 'Not supported'} on the development viewers.** {_n(h7['n'])} rows.")
    add("")

    # ------------------------------------------------------------ gate 3
    L.extend(gate3_lines(g3))

    # ------------------------------------------------------------ gate 4
    L.extend(gate4_lines(g4, res.get("step_by_third"), "27,285 minus the 1,000 development viewers"))

    # ------------------------------------------------------------ open points
    add("## Open points")
    add("")
    add("Each of these is for Aru. A point that has been decided says so; the others are open.")
    add("")
    k = 0
    if g4 and not g4["pass"]:
        k += 1
        pick = lambda sh: next((r for r in g4["grid"] if r["slope"] == g4["verdict_slope"] and r["shift"] == sh), {})
        lo_, hi_ = pick(-g4["shift_sd"]), pick(g4["shift_sd"])
        add(f"{k}. **The H2 rule is short of power at the framework's slope, and the part that falls short is finding the peak.** "
            f"At a slope of {_n(g4['verdict_slope'], 2)} the two-lines test finds a peak in both thirds in "
            f"{_pct(lo_.get('both_peaks'), 0)} of samples (shrinks) and {_pct(hi_.get('both_peaks'), 0)} (grows), while delta's interval "
            f"excludes zero in {_pct(lo_.get('moved'), 0)} and {_pct(hi_.get('moved'), 0)}. For comparison, the one model itself shows "
            f"a rising then falling slope, each significant, in {_pct(lo_.get('model_peak'), 0)} and {_pct(hi_.get('model_peak'), 0)} of "
            f"those samples, and in {_pct(pick(0.0).get('model_peak'), 0)} when the planted peak stays put (a peak is planted there "
            "too, so that is a correct finding). *One option, not applied and not tested for false peaks:* read the existence "
            "of a peak from the one model as well. Before that could be a rule it would need its own check that a curve which "
            "only flattens is not called a peak, and a new pass through this gate. The other option is to keep the rule and "
            "report the movement part of H2 as not testable. **Decided by Aru on 23 December 2026: the rule is kept.** The "
            "movement part of H2 is reported as not testable with these scores, and the first option is not pursued.")
    if sb:
        k += 1
        add(f"{k}. **Step barely varies between viewers** ({_pct(sb['s']['viewers'])} of its variance; framework, open decision A). "
            "H1 and the moving step are claims about the viewer, and this score mostly describes the video.")
    k += 1
    add(f"{k}. **The video control is thin on 1,000 viewers.** Each pool video has about 6 development rows, so \"the video's stay "
        f"rate among other viewers\" is a mean of about 5 outcomes ({_n(c['video_rate_missing'])} analysed rows had no other "
        f"viewer and took the overall rate). On 27K it is a mean of about 150. Development estimates carry more noise from "
        f"this control than confirmatory ones will.")
    if not g0["caption_pass"]:
        k += 1
        add(f"{k}. **Caption coverage is a stated limit** ({_pct(g0['caption_coverage'])}; framework, open decision B). The median "
            f"history keeps {_n(c['median_text_history'], 0)} of {_n(c['median_depth'], 0)} videos.")
    k += 1
    add(f"{k}. **Viewer ids are not verified on data.** See Gate 0.")
    add("")
    add("## How this run differs from the first")
    add("")
    add("- **Scores.** Step and nearby exposure are computed by `taste.prefix_scores`, the same formulas arranged to normalise a "
        "viewer's history once. On the rows of the first run the two versions agree to within 3 × 10⁻¹⁵ (checked by hand, 22 "
        "December 2026), so the score file's hash differs from the first report's and the scores do not.")
    add("- **Rows.** The screen rule leaves out the random rows of tabs that are not full-screen. Caches are kept per set of rows.")
    add("- **H2.** Delta comes from one model on all rows. The simulation plants the shift as a line in nearby exposure; the "
        "first run planted it as a step between thirds.")
    add("- **Placebo.** Twenty shuffles judged on readings, where the first run had one shuffle judged on eight intervals.")
    add("- **Gate 4.** Read at a fixed slope of 0.10, where the first run used the slope seen on the development rows.")
    add("")
    add("## Shortcuts in the code")
    add("")
    add("The choices the framework fixes are listed there under \"Choices fixed on the development run\". These belong to the code:")
    add("")
    add("- The one model for delta is fitted by maximum likelihood: a grid of starting points, then damped Gauss-Newton steps on "
        "the break while the other coefficients are refitted. It is a segmented regression with the break written as a line in "
        "nearby exposure, and is this project's own construction.")
    add("- Bootstrap resamples refit that model from the full-sample estimate, without the grid.")
    add("- When not both thirds have a peak, delta is not bootstrapped in the placebo runs and the full-rule check, because no "
        "reading depends on it.")
    add("")

    # ------------------------------------------------------------ cost
    add("## What the run took")
    add("")
    tag = res.get("scoring", {}).get("row_set", "")
    group = lambda prefix: sum(v for kk, v in tm.items() if kk.startswith(prefix) and isinstance(v, (int, float)))
    lines = [("Read and index logs", tm.get("read_logs")), ("Filter the captions file", tm.get("captions")),
             ("Embed pool videos, bge-m3", tm.get("embed_pool_bge-m3")), ("Embed pool videos, e5-large", tm.get("embed_pool_e5-large")),
             ("Probe for model choice", tm.get(f"model_choice-{tag}")),
             (f"Embed all history captions with {chosen} (done in the first run, reused)", tm.get("embed_all")),
             ("Score rows, own history", tm.get(f"scores2-{chosen}-own-{tag}")),
             ("Score rows, partner history", tm.get(f"scores2-{chosen}-partner-{tag}")),
             (f"Score rows for {g3['n_shuffles']} placebo shuffles, own and partner history", group(f"scores2-{chosen}-placebo")),
             ("Probes for the placebo shuffles", group(f"probe-{chosen}-placebo")),
             ("The four rules on the placebo shuffles", group(f"placebo-readings-{chosen}")),
             ("H2 with bootstrap", tm.get("h2")), ("H1", tm.get("h1")), ("H5", tm.get("h5")), ("H7", tm.get("h7")),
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
        conf_rows = FULL_27K["random_rows"] - c.get("random_rows_all_screens", c["random_rows"])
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
            add(f"- **Scoring.** {_n(conf_rows)} random rows against {per_pass / max(res['scoring']['rows'], 1) * 1000:.1f} ms per row "
                f"here: about {_hours(per_pass * conf_rows / max(res['scoring']['rows'], 1))} per pass with "
                f"{res['scoring']['n_jobs']} processes, if histories are as long as here; two passes are needed (own and partner "
                "history). The embedding matrix would no longer fit in memory, which this figure does not allow for.")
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
    add(".venv/bin/python -m harness.kuairand dev --check-sims 4")
    add("```")
    add("")
    return "\n".join(L)

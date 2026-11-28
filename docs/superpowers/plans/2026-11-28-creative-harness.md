# Creative Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Python engine that turns a brief + ICP into one finished piece of content plus a full decision trace, scoring every option for familiarity, novelty and returning novelty against the ICP's reference media, and a static viewer that shows the trace.

**Architecture:** Twelve stages, each a function that reads and writes files under `runs/<run_id>/` and appends events to one `trace.json`. Generators, LLMs and vision models are called through one gateway module, which has a fake mode so everything is testable offline. Measuring (embeddings + taste maths) runs locally with no LLM involved.

**Tech Stack:** Python 3.11+, `fal-client`, `openai` (OpenAI-compatible client pointed at fal's OpenRouter endpoint), `numpy`, `torch`, `open_clip_torch`, `dreamsim`, `transformers` (DINOv2), `vendi-score`, `opencv-python`, `librosa`, `ffmpeg` (CLI), `pytest`. Viewer: one HTML file with vanilla JS.

**Spec:** `docs/design.md` (research: `docs/research.md`). Runs on an Apple Silicon Mac: use `mps` for torch where available, else CPU.

## Global Constraints

- No LLM produces familiarity, novelty, returning novelty or band fit. These come only from `harness/taste.py`.
- Critic panel = 3 vision models from families different from the planner family; every pair judged in both orders; a flip is a tie.
- Taste: k = 5; band low edge = 75th percentile of held-out typical novelty; band high edge = 25th percentile of off-topic novelty; band fit 1 inside, linear to 0 at a distance of one band width outside.
- Selection: drop any candidate with a failure flag; rank by `0.5 * band_fit + 0.5 * bt_normalised`; returning novelty breaks ties; keep top 2–3.
- Video taste frames: 0 s, 1 s, midpoint; first frame reported separately.
- Revision: at most 2 rounds; keep best version, not last.
- Budget: hard cap `brief.constraints.budget_usd`; stop before any call that would exceed it.
- Each reference set ≥ 30 items before scoring runs; fewer is an error, not a warning.
- Every decision-tree node has 3–5 options, each with a non-empty `reason`.
- Scraped media is stored under `runs/<run_id>/refs/` only and never published.
- JSON field names in Task 1 are fixed; add fields, never rename.
- Borrowed stories: public-domain tales, myths, well-known tropes only.

## Review Focus

- Reference images that are near-identical or a set with zero variance → taste maths must not return NaN; scores still finite.
- A fal or LLM call that errors or times out → retried twice, logged in the trace, the branch marked failed, the run continues.
- A judge reply that isn't parseable as A/B/tie → counted as a tie and logged, never crashes ranking.
- Budget reached mid-run → pipeline stops cleanly, writes trace and viewer for what exists.
- Rendered clip with no audio track or shorter than 1 s → checks return a failure flag, not an exception.

**Not in this plan (only if time on the day):** Evals 2, 5 and 6; the Tier 2 GPU service itself (a small FastAPI wrapper around HPSv3 and VideoReward on a rented GPU); Tier 3 (engagement predictor, diffusion familiarity).

---

## File Structure

```
harness/
  config.py        # constants from Global Constraints, env (FAL_KEY, HARNESS_FAKE)
  contracts.py     # dataclasses + JSON load/save for Brief, Audience, Node, Option, TraceEvent
  trace.py         # Trace: append events, track cost, enforce budget
  gateway.py       # fal + LLM calls, retries, fake mode
  embed.py         # image embedders: dreamsim, clip, dinov2
  taste.py         # familiarity, novelty, returning, band calibration, band fit
  intake.py        # build brief, propose ICP
  research.py      # audience research, load/validate reference sets
  collect.py       # download public media into refs/ (scraping tool)
  planner.py       # decision tree
  ideation.py      # multi-family concepts, Vendi filter
  explore.py       # one still per concept
  critic.py        # pairwise panel, Bradley–Terry
  select.py        # selection rule
  render.py        # video + audio generation, beat-aligned assembly
  checks.py        # motion onset, audio onset, beat alignment, frame-1 saliency
  revise.py        # targeted revision loop
  pipeline.py      # run() and run_baseline()
  evals.py         # eval1, eval3, eval4 sheet, eval7 coverage
viewer/viewer.html
tests/ (one test file per module, plus tests/fixtures/)
```

---

### Task 1: Contracts, config and trace

**Files:**
- Create: `harness/config.py`, `harness/contracts.py`, `harness/trace.py`, `pyproject.toml`
- Test: `tests/test_contracts.py`, `tests/test_trace.py`

**Interfaces:**
- Produces:
  - `config.K = 5`, `config.BAND_TYPICAL_PCT = 75`, `config.BAND_FAR_PCT = 25`, `config.W_BAND = 0.5`, `config.W_BT = 0.5`, `config.MAX_REVISIONS = 2`, `config.MIN_REFS = 30`, `config.FAKE: bool` (env `HARNESS_FAKE=1`)
  - Dataclasses with the exact fields of the spec's Data contracts: `ICP`, `Brief`, `Audience`, `Option`, `Node`, `TraceEvent`; `save_json(obj, path)`, `load_brief(path) -> Brief`, `load_audience(path) -> Audience`, `load_tree(path) -> list[Node]`
  - `class Trace(path: Path, budget_usd: float)` with `log(stage:int, node:str, action:str, model:str, input:str, output:str, cost_usd:float, note:str) -> None`, `spent() -> float`, `can_spend(cost_usd: float) -> bool`; raises `BudgetExceeded` from `log` if the cap would be passed.

- [ ] **Step 1: Write failing tests**

```python
def test_brief_round_trip(tmp_path):
    b = Brief(brief="x", goal="y", icp=ICP(age_range="18-24", region="UK", platforms=["tiktok"], interests=[], confirmed_by="person"),
              examples=[], constraints={"max_seconds": None, "must_include": [], "budget_usd": 10.0})
    save_json(b, tmp_path/"brief.json")
    assert load_brief(tmp_path/"brief.json") == b

def test_node_requires_3_to_5_options():
    with pytest.raises(ValueError):
        Node(id="hook.text", parent=None, question="q", options=[Option(id="a", value="v", reason="r", by="m")], chosen=None)

def test_option_requires_reason():
    with pytest.raises(ValueError):
        Option(id="a", value="v", reason="", by="m")

def test_trace_appends_and_sums_cost(tmp_path):
    t = Trace(tmp_path/"trace.json", budget_usd=1.0)
    t.log(7, "hook.text", "compare", "m", "in", "out", 0.25, "note")
    assert t.spent() == 0.25 and len(json.loads((tmp_path/"trace.json").read_text())) == 1

def test_trace_blocks_over_budget(tmp_path):
    t = Trace(tmp_path/"trace.json", budget_usd=0.5)
    t.log(5, "n", "gen", "m", "", "", 0.4, "")
    with pytest.raises(BudgetExceeded):
        t.log(5, "n", "gen", "m", "", "", 0.2, "")
```

- [ ] **Step 2: Run** `pytest tests/test_contracts.py tests/test_trace.py -v` — Expected: FAIL (import errors)
- [ ] **Step 3: Implement** the dataclasses (validation in `__post_init__`), `save_json`/loaders via `dataclasses.asdict`, and `Trace` (rewrites the JSON list on each `log`; cost check before append).
- [ ] **Step 4: Run** the same command — Expected: PASS
- [ ] **Step 5: Commit** `git commit -am "feat: contracts, config, trace with budget cap"`

---

### Task 2: Model gateway with fake mode

**Files:**
- Create: `harness/gateway.py`
- Test: `tests/test_gateway.py`

**Interfaces:**
- Consumes: `Trace`, `config.FAKE`
- Produces:
  - `chat(model: str, messages: list[dict], trace: Trace, stage: int, node: str) -> str` — OpenAI client with `base_url="https://fal.run/openrouter/router/openai/v1"` and header `Authorization: Key $FAL_KEY`
  - `vision(model: str, prompt: str, image_paths: list[Path], trace, stage, node) -> str` — same client, images as data URLs
  - `generate(endpoint: str, arguments: dict, trace, stage, node, est_cost_usd: float) -> dict` — `fal_client.subscribe`
  - `download(url: str, dest: Path) -> Path`
  - `class GatewayError(Exception)`
  - Behaviour: checks `trace.can_spend(est_cost_usd)` first; 2 retries with 2 s and 8 s back-off; on final failure logs action `"error"` and raises `GatewayError`. In fake mode: `chat`/`vision` return a deterministic string from a hash of inputs (or a registered canned reply), `generate` writes a solid-colour 512×512 PNG (colour from hash) or a 2 s test MP4 via ffmpeg and returns `{"images":[{"url": "file://..."}]}` / `{"video":{"url":...}}`.

- [ ] **Step 1: Write failing tests**

```python
def test_fake_generate_is_deterministic(fake_env, tmp_trace):
    a = generate("fal-ai/flux/schnell", {"prompt": "x"}, tmp_trace, 5, "c1", 0.01)
    b = generate("fal-ai/flux/schnell", {"prompt": "x"}, tmp_trace, 5, "c1", 0.01)
    assert a == b

def test_retries_then_raises_and_logs(monkeypatch, tmp_trace):
    calls = []
    monkeypatch.setattr(gateway, "_real_generate", lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(GatewayError):
        generate("e", {}, tmp_trace, 9, "n", 0.0)
    assert len(calls) == 3 and tmp_trace.events()[-1]["action"] == "error"

def test_budget_checked_before_call(fake_env, tmp_path):
    t = Trace(tmp_path/"t.json", budget_usd=0.01)
    with pytest.raises(BudgetExceeded):
        generate("e", {}, t, 5, "n", 0.05)
```

(Add `Trace.events() -> list[dict]` in Task 1's file if missing; conftest provides `fake_env` and `tmp_trace` fixtures.)

- [ ] **Step 2: Run** `pytest tests/test_gateway.py -v` — FAIL
- [ ] **Step 3: Implement** as specified; real calls behind `_real_chat`, `_real_vision`, `_real_generate` so tests can patch them.
- [ ] **Step 4: Run** — PASS
- [ ] **Step 5: Commit** `git commit -am "feat: gateway with retries, budget check, fake mode"`

---

### Task 3: Embeddings and taste scores

**Files:**
- Create: `harness/embed.py`, `harness/taste.py`
- Test: `tests/test_taste.py`, `tests/test_embed.py`

**Interfaces:**
- Produces:
  - `embed_images(paths: list[Path], kind: Literal["dreamsim","clip","dinov2"]) -> np.ndarray` (L2-normalised rows); models cached per process; device auto (cuda, mps, cpu)
  - `familiarity(x: np.ndarray, N: np.ndarray, k: int = config.K) -> float` — mean of top-k cosine sims to N
  - `novelty(x: np.ndarray, N: np.ndarray) -> float` — `1 - cos(x, mean(N) normalised)`
  - `returning(x: np.ndarray, F: np.ndarray, N: np.ndarray, k: int = config.K) -> float` — `topk(F) - topk(N)`
  - `score_candidate(x_by_kind: dict[str, np.ndarray], refs: dict[str, dict[str, np.ndarray]]) -> dict` → `{"dreamsim": {"familiarity":…, "novelty":…, "returning":…}, "clip": {...}}`
  - All functions return finite floats when a set has zero variance or fewer than k items (use `min(k, len(N))`; if mean vector has zero norm, novelty = 1.0).

- [ ] **Step 1: Write failing tests**

```python
def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)

def test_familiarity_is_mean_of_top_k():
    N = np.stack([unit([1,0]), unit([0,1]), unit([1,1])])
    assert familiarity(unit([1,0]), N, k=2) == pytest.approx((1.0 + np.cos(np.pi/4)) / 2)

def test_novelty_zero_at_centroid():
    N = np.stack([unit([1,0.1]), unit([1,-0.1])])
    assert novelty(unit([1,0]), N) == pytest.approx(0.0, abs=1e-9)

def test_returning_positive_when_closer_to_formative():
    N = np.stack([unit([1,0])]*6); F = np.stack([unit([0,1])]*6)
    assert returning(unit([0.2,1]), F, N) > 0

def test_degenerate_sets_are_finite():
    N = np.stack([unit([1,0])]*3)
    for v in (familiarity(unit([0,1]), N), novelty(unit([0,1]), N)):
        assert np.isfinite(v)

@pytest.mark.slow
def test_embed_shapes(tmp_images):
    E = embed_images(tmp_images, "clip")
    assert E.shape[0] == len(tmp_images) and np.allclose(np.linalg.norm(E, axis=1), 1, atol=1e-4)
```

- [ ] **Step 2: Run** `pytest tests/test_taste.py -v` — FAIL
- [ ] **Step 3: Implement** taste maths in numpy; `embed.py` loads `dreamsim(pretrained=True)` (ensemble default), OpenCLIP `ViT-L-14`, and `facebook/dinov2-large` via transformers (CLS token).
- [ ] **Step 4: Run** `pytest tests/test_taste.py -v` then `pytest -m slow tests/test_embed.py -v` on the laptop — PASS
- [ ] **Step 5: Commit** `git commit -am "feat: embeddings and taste scores"`

---

### Task 4: Band calibration and Eval 1

**Files:**
- Modify: `harness/taste.py`
- Create: `harness/evals.py`
- Test: `tests/test_band.py`

**Interfaces:**
- Consumes: `novelty`, `familiarity`, `embed_images`
- Produces:
  - `calibrate_band(N: np.ndarray, far: np.ndarray, holdout: float = 0.2, seed: int = 0) -> tuple[float, float, np.ndarray]` → `(low, high, N_train)`; low = 75th pct of held-out novelty vs `N_train`, high = 25th pct of far novelty vs `N_train`; if `low >= high`, set both to their midpoint ± 0.01 and log nothing (caller logs)
  - `band_fit(nov: float, low: float, high: float) -> float` — 1 inside; outside, `max(0, 1 - dist/(high-low))`
  - `eval1_separation(N: np.ndarray, far: np.ndarray) -> dict` → `{"heldout_fam_mean":…, "far_fam_mean":…, "passed": heldout_fam_mean > far_fam_mean}`

- [ ] **Step 1: Write failing tests**

```python
def test_band_fit_shape():
    assert band_fit(0.3, 0.2, 0.4) == 1.0
    assert band_fit(0.5, 0.2, 0.4) == pytest.approx(0.5)
    assert band_fit(0.9, 0.2, 0.4) == 0.0

def test_calibrate_orders_low_below_high(clustered_and_far):
    N, far = clustered_and_far
    low, high, N_train = calibrate_band(N, far)
    assert low < high and len(N_train) == int(round(len(N) * 0.8))

def test_eval1_passes_on_separable_data(clustered_and_far):
    assert eval1_separation(*clustered_and_far)["passed"]
```

(`clustered_and_far` fixture: 40 unit vectors near one direction + 50 random unit vectors, seed 0.)

- [ ] **Step 2: Run** `pytest tests/test_band.py -v` — FAIL
- [ ] **Step 3: Implement** as specified.
- [ ] **Step 4: Run** — PASS
- [ ] **Step 5: Commit** `git commit -am "feat: band calibration and eval 1"`

---

### Task 5: Intake, audience research and reference collection

**Files:**
- Create: `harness/intake.py`, `harness/research.py`, `harness/collect.py`
- Test: `tests/test_intake.py`, `tests/test_research.py`

**Interfaces:**
- Consumes: `chat`, `Brief`, `Audience`, `Trace`
- Produces:
  - `propose_icp(brief_text: str, planner_model: str, trace) -> ICP` (`confirmed_by="proposed"`)
  - `build_brief(path_in: Path, run_dir: Path, planner_model: str, trace) -> Brief` — reads a user YAML/JSON; if `icp` missing, calls `propose_icp`, prints it and requires interactive `y` before setting `confirmed_by="person"`
  - `research_audience(brief: Brief, planner_model: str, trace) -> Audience` — LLM returns creators, sounds, formats, accent, eras; `eras.teen_years` = birth years from `age_range` + 13..19; `eras.home_era` = teen_years shifted back 25 years (both stored as `[start, end]`)
  - `collect(urls: list[str], out_dir: Path) -> list[Path]` — downloads public images/videos with `yt-dlp` / `gallery-dl`, extracts a frame at 1 s from videos with ffmpeg; skips failures
  - `load_refs(dir: Path, min_items: int = config.MIN_REFS) -> list[Path]` — raises `ValueError` naming the folder and count if fewer than `min_items`

- [ ] **Step 1: Write failing tests**

`derive_eras(age_range: str, current_year: int) -> dict`: birth range = `[current_year - max_age, current_year - min_age]`; teen_years = `[birth_start + 13, birth_end + 19]` capped at `current_year`; home_era = teen_years minus 25 years.

```python
def test_eras_from_age_range():
    assert derive_eras("18-24", 2026) == {"teen_years": [2015, 2026], "home_era": [1990, 2001]}

def test_load_refs_rejects_small_set(tmp_path):
    for i in range(5): (tmp_path/f"{i}.png").write_bytes(PNG_1PX)
    with pytest.raises(ValueError, match="5"):
        load_refs(tmp_path)

def test_propose_icp_marks_proposed(fake_env, tmp_trace):
    assert propose_icp("brief", "planner-model", tmp_trace).confirmed_by == "proposed"
```

- [ ] **Step 2: Run** `pytest tests/test_intake.py tests/test_research.py -v` — FAIL
- [ ] **Step 3: Implement**; LLM prompts ask for strict JSON; on invalid JSON retry once with the error appended, then raise.
- [ ] **Step 4: Run** — PASS
- [ ] **Step 5: Commit** `git commit -am "feat: intake, audience research, reference collection"`

---

### Task 6: Planner tree and divergent ideation

**Files:**
- Create: `harness/planner.py`, `harness/ideation.py`
- Test: `tests/test_planner.py`, `tests/test_ideation.py`

**Interfaces:**
- Consumes: `chat`, `Node`, `Option`, `Brief`, `Audience`
- Produces:
  - `NODE_ORDER = ["format", "story", "hook.text", "hook.visual", "hook.audio", "style", "sound", "shots"]`
  - `build_tree(brief, audience, planner_model: str, trace) -> list[Node]` — one `Node` per `NODE_ORDER` entry, 3–5 options each; `story` options must name a public-domain or trope source and one of `ARCS = ["rags to riches", "man in a hole", "cinderella", "tragedy", "icarus", "oedipus"]`
  - `ideate(tree: list[Node], families: list[str], per_family: int, trace) -> list[dict]` — concepts `{"id", "by", "text", "node_choices": {node_id: option_id}}`; each family asked separately, then once more with prior concepts in context ("make these different")
  - `diverse_subset(concepts: list[dict], max_keep: int = 12, sim_threshold: float = 0.9) -> tuple[list[dict], float]` — embeds concept text with `openrouter/router/openai/v1/embeddings` (fake: hash vectors), drops any concept with cosine ≥ 0.9 to a kept one, returns kept list + Vendi score of kept set

- [ ] **Step 1: Write failing tests**

```python
def test_tree_has_all_nodes_and_valid_options(fake_env_with_canned_tree, tmp_trace):
    tree = build_tree(BRIEF, AUDIENCE, "planner", tmp_trace)
    assert [n.id for n in tree] == NODE_ORDER
    assert all(3 <= len(n.options) <= 5 and all(o.reason for o in n.options) for n in tree)

def test_story_options_name_an_arc(fake_env_with_canned_tree, tmp_trace):
    story = next(n for n in build_tree(BRIEF, AUDIENCE, "planner", tmp_trace) if n.id == "story")
    assert all(any(a in o.value.lower() for a in ARCS) for o in story.options)

def test_diverse_subset_drops_duplicates():
    cs = [{"id": "a", "text": "same"}, {"id": "b", "text": "same"}, {"id": "c", "text": "other"}]
    kept, vendi = diverse_subset(cs, embed_fn=lambda texts: np.array([[1,0],[1,0],[0,1]], float))
    assert [c["id"] for c in kept] == ["a", "c"] and vendi == pytest.approx(2.0, rel=1e-3)
```

(`diverse_subset` takes an optional `embed_fn` for tests; Vendi via the `vendi_score` package with a cosine kernel.)

- [ ] **Step 2: Run** — FAIL
- [ ] **Step 3: Implement**; invalid trees (wrong option count, missing reason, no arc) trigger one regeneration with the validation error, then raise.
- [ ] **Step 4: Run** — PASS
- [ ] **Step 5: Commit** `git commit -am "feat: planner tree and divergent ideation"`

---

### Task 7: Cheap exploration and scoring

**Files:**
- Create: `harness/explore.py`
- Test: `tests/test_explore.py`

**Interfaces:**
- Consumes: `generate`, `download`, `embed_images`, `score_candidate`, `band_fit`
- Produces:
  - `make_stills(concepts, run_dir: Path, endpoint: str = "fal-ai/flux/schnell", lora_url: str | None = None, lora_scales: tuple = (), trace=None) -> list[dict]` → each `{"concept_id", "still": Path, "lora_scale": float | None}`
  - `score_stills(stills, refs_emb: dict, band: tuple[float, float]) -> list[dict]` — adds `"scores"` (per kind) and `"band_fit"` computed on the **dreamsim** novelty
  - Failed generations are logged and skipped, never raised.

- [ ] **Step 1: Write failing tests**

```python
def test_one_still_per_concept(fake_env, tmp_trace, tmp_path):
    out = make_stills([{"id": "c1", "text": "x"}, {"id": "c2", "text": "y"}], tmp_path, trace=tmp_trace)
    assert [s["concept_id"] for s in out] == ["c1", "c2"] and all(s["still"].exists() for s in out)

def test_failed_generation_is_skipped(monkeypatch, fake_env, tmp_trace, tmp_path):
    monkeypatch.setattr(explore, "generate", lambda *a, **k: (_ for _ in ()).throw(GatewayError("x")))
    assert make_stills([{"id": "c1", "text": "x"}], tmp_path, trace=tmp_trace) == []

def test_score_stills_adds_band_fit(stills_with_fake_embeddings):
    out = score_stills(*stills_with_fake_embeddings)
    assert all(0.0 <= s["band_fit"] <= 1.0 and "dreamsim" in s["scores"] for s in out)
```

- [ ] **Step 2–4: Run / implement / run** — `pytest tests/test_explore.py -v`, FAIL then PASS
- [ ] **Step 5: Commit** `git commit -am "feat: stills and taste scoring"`

---

### Task 8: Critic panel, Bradley–Terry and Eval 3

**Files:**
- Create: `harness/critic.py`
- Modify: `harness/evals.py`
- Test: `tests/test_critic.py`

**Interfaces:**
- Consumes: `vision`
- Produces:
  - `RUBRIC` (prompt text): compare A and B for this ICP on hook concreteness, clarity, fit to the ICP, and craft; reply as JSON `{"winner": "A"|"B"|"tie", "reason": str, "flags_A": [str], "flags_B": [str]}`
  - `judge_pair(a: Path, b: Path, icp: ICP, model: str, trace) -> dict` — calls `vision` twice (A,B then B,A); maps the second answer back; if the two disagree → `"tie"`; unparseable → `"tie"` with `flags=[]` and an `"unparseable"` note
  - `run_panel(items: list[dict], icp, models: list[str], trace) -> dict` → `{"bt": {id: float}, "flags": {id: list[str]}, "flip_rate": float, "comparisons": list}` over all pairs × models
  - `bradley_terry(wins: dict[tuple[str,str], float], ids: list[str], iters: int = 200) -> dict[str, float]` — MM algorithm; a tie counts 0.5 to each; scores normalised to [0, 1] (min→0, max→1; all equal → 0.5)
  - `eval3_flip_rate(panel_result) -> dict` → `{"flip_rate": …}`

- [ ] **Step 1: Write failing tests**

```python
def test_disagreeing_orders_become_tie(monkeypatch, tmp_trace):
    replies = iter(['{"winner":"A","reason":"r","flags_A":[],"flags_B":[]}',
                    '{"winner":"A","reason":"r","flags_A":[],"flags_B":[]}'])  # second call is B,A → maps to B
    monkeypatch.setattr(critic, "vision", lambda *a, **k: next(replies))
    assert judge_pair(P1, P2, ICP_X, "m", tmp_trace)["winner"] == "tie"

def test_unparseable_is_tie(monkeypatch, tmp_trace):
    monkeypatch.setattr(critic, "vision", lambda *a, **k: "I like the first one")
    assert judge_pair(P1, P2, ICP_X, "m", tmp_trace)["winner"] == "tie"

def test_bradley_terry_orders_consistent_winner():
    s = bradley_terry({("a","b"): 1.0, ("a","c"): 1.0, ("b","c"): 1.0}, ["a","b","c"])
    assert s["a"] == 1.0 and s["c"] == 0.0 and 0 < s["b"] < 1
```

- [ ] **Step 2–4: Run / implement / run** — `pytest tests/test_critic.py -v`
- [ ] **Step 5: Commit** `git commit -am "feat: critic panel, bradley-terry, eval 3"`

---

### Task 9: Selection rule

**Files:**
- Create: `harness/select.py`
- Test: `tests/test_select.py`

**Interfaces:**
- Consumes: outputs of `score_stills` and `run_panel`
- Produces: `select_top(stills: list[dict], panel: dict, n: int = 3) -> list[dict]` — drop flagged; rank by `config.W_BAND * band_fit + config.W_BT * bt`; ties broken by dreamsim `returning` (higher first); returns up to `n`, each with `"rank_reason"` text naming the three numbers

- [ ] **Step 1: Write failing tests**

```python
def test_flagged_dropped_and_ranked():
    stills = [mk("a", band=1.0, ret=0.0), mk("b", band=0.5, ret=0.0), mk("c", band=1.0, ret=0.0)]
    panel = {"bt": {"a": 1.0, "b": 1.0, "c": 0.0}, "flags": {"a": [], "b": [], "c": ["text unreadable"]}}
    assert [s["concept_id"] for s in select_top(stills, panel, n=3)] == ["a", "b"]

def test_returning_breaks_ties():
    stills = [mk("a", band=1.0, ret=0.1), mk("b", band=1.0, ret=0.3)]
    panel = {"bt": {"a": 0.5, "b": 0.5}, "flags": {"a": [], "b": []}}
    assert select_top(stills, panel)[0]["concept_id"] == "b"
```

- [ ] **Step 2–4: Run / implement / run** — `pytest tests/test_select.py -v`
- [ ] **Step 5: Commit** `git commit -am "feat: selection rule"`

---

### Task 10: Render and beat-aligned assembly

**Files:**
- Create: `harness/render.py`
- Test: `tests/test_render.py`

**Interfaces:**
- Consumes: `generate`, `download`, tree choices for `format`, `sound`, `shots`
- Produces:
  - `render_branch(branch: dict, tree: list[Node], run_dir: Path, models: dict, trace) -> Path` — `models` keys: `"i2v"`, `"music"`, `"tts"`; for `format` still/carousel → upscale only and return image path(s) folder
  - `beat_times(audio: Path) -> np.ndarray` — `librosa.beat.beat_track`, seconds
  - `snap_cuts_to_beats(cut_times: list[float], beats: np.ndarray) -> list[float]` — each cut moved to the nearest beat; order preserved; duplicates dropped
  - `assemble(clips: list[Path], audio: Path | None, cut_times: list[float], out: Path) -> Path` — ffmpeg concat + audio mux

- [ ] **Step 1: Write failing tests**

```python
def test_snap_moves_to_nearest_beat():
    assert snap_cuts_to_beats([0.9, 2.1, 2.2], np.array([0.0, 1.0, 2.0, 3.0])) == [1.0, 2.0]

def test_assemble_produces_playable_file(tmp_path, two_test_clips, test_tone):
    out = assemble(two_test_clips, test_tone, [1.0], tmp_path/"out.mp4")
    assert out.exists() and probe_duration(out) > 1.0
```

- [ ] **Step 2–4: Run / implement / run** — `pytest tests/test_render.py -v`
- [ ] **Step 5: Commit** `git commit -am "feat: render and beat-aligned assembly"`

---

### Task 11: Video checks

**Files:**
- Create: `harness/checks.py`
- Test: `tests/test_checks.py`

**Interfaces:**
- Produces:
  - `motion_onset(video: Path, window_s: float = 1.0) -> dict` — Farnebäck optical flow mean magnitude per frame pair in the window; `{"onset": bool, "peak_ratio": float}`; onset if `max(flow[1:]) >= 2 * flow[0]` or a scene cut (histogram correlation < 0.5 between consecutive frames) occurs in the window
  - `audio_onset(video: Path, window_s: float = 1.0) -> dict` — `{"onset": bool, "first_onset_s": float | None}` via `librosa.onset.onset_detect`; no audio track → `{"onset": False, "first_onset_s": None, "flag": "no audio"}`
  - `beat_alignment(cut_times: list[float], beats: np.ndarray) -> float` — `1 - mean(min_dist / (median_beat_interval/2))`, clipped to [0, 1]; no cuts → 1.0; fewer than 2 beats → 0.0
  - `frame_scores(video: Path, refs_emb, band) -> dict` — taste scores on frames at 0 s, 1 s, midpoint; `"first_frame"` reported separately
  - `frame1_saliency(video: Path) -> dict` — DeepGaze IIE log-density on the first frame (with the repo's centre-bias template); `{"top10_mass": float}` = share of predicted fixation mass in the top 10% of pixels; marked `@pytest.mark.slow` in tests
  - `gpu_scores(piece: Path, service_url: str | None) -> dict` — POSTs to the Tier 2 GPU service (HPSv3 for stills, VideoReward for clips); returns `{}` when `service_url` is None so the pipeline runs without a GPU
  - `run_checks(piece: Path, cut_times, beats, refs_emb, band) -> dict` with `"flags": list[str]` (e.g. `"no motion onset in first second"`, `"no audio hook"`, `"too short"` when duration < 1 s)

- [ ] **Step 1: Write failing tests**

```python
def test_beat_alignment_perfect_and_worst():
    beats = np.array([0.0, 1.0, 2.0, 3.0])
    assert beat_alignment([1.0, 2.0], beats) == 1.0
    assert beat_alignment([1.5], beats) == 0.0

def test_static_clip_has_no_motion_onset(static_clip):
    assert motion_onset(static_clip)["onset"] is False

def test_moving_clip_has_onset(clip_motion_starts_at_half_second):
    assert motion_onset(clip_motion_starts_at_half_second)["onset"] is True

def test_silent_clip_flags(static_clip):
    assert "no audio hook" in run_checks(static_clip, [], np.array([]), None, None)["flags"]

def test_short_clip_flags(half_second_clip):
    assert "too short" in run_checks(half_second_clip, [], np.array([]), None, None)["flags"]
```

(Fixtures built with ffmpeg `testsrc`/`color` sources in `tests/conftest.py`; `refs_emb=None` skips taste frames.)

- [ ] **Step 2–4: Run / implement / run** — `pytest tests/test_checks.py -v`
- [ ] **Step 5: Commit** `git commit -am "feat: video checks"`

---

### Task 12: Revision loop, pipeline and baseline

**Files:**
- Create: `harness/revise.py`, `harness/pipeline.py`, `harness/__main__.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: everything above
- Produces:
  - `FLAG_TO_NODE = {"no motion onset in first second": "hook.visual", "no audio hook": "hook.audio", "text unreadable": "hook.text", "off-beat cuts": "shots", "too short": "shots"}`
  - `revise(branch, tree, flags, run_dir, models, trace, round_no: int) -> dict` — regenerates only the node(s) mapped from `flags` (new option appended with `status="revised"`), re-renders, re-checks
  - `run(brief_path: Path, run_dir: Path, models: dict) -> Path` — stages 1–12 in order; per branch up to `config.MAX_REVISIONS` rounds; keeps the best by `(len(flags), -score)`; on `BudgetExceeded` stops and still writes `trace.json`, `tree.json` and `viewer.html`; returns final piece path
  - `run_baseline(brief_path, run_dir, models) -> Path` — one `chat` call writes one prompt from brief + ICP text; same `i2v`/`music` models; no research, tree or scoring
  - CLI: `python -m harness run brief.yaml --run-dir runs/x` and `python -m harness baseline brief.yaml --run-dir runs/x-base`

- [ ] **Step 1: Write failing tests**

```python
def test_end_to_end_fake_run(fake_env, fixture_brief_with_refs, tmp_path):
    final = run(fixture_brief_with_refs, tmp_path, FAKE_MODELS)
    assert final.exists() and (tmp_path/"trace.json").exists() and (tmp_path/"viewer.html").exists()

def test_revision_capped_and_best_kept(fake_env_always_flagged, fixture_brief_with_refs, tmp_path):
    run(fixture_brief_with_refs, tmp_path, FAKE_MODELS)
    rounds = [e for e in json.loads((tmp_path/"trace.json").read_text()) if e["action"] == "revise"]
    assert max(int(e["note"].split("round ")[1].split()[0]) for e in rounds) <= 2

def test_budget_stop_still_writes_outputs(fake_env, fixture_brief_tiny_budget, tmp_path):
    run(fixture_brief_tiny_budget, tmp_path, FAKE_MODELS)
    assert (tmp_path/"viewer.html").exists()

def test_baseline_skips_tree(fake_env, fixture_brief_with_refs, tmp_path):
    run_baseline(fixture_brief_with_refs, tmp_path, FAKE_MODELS)
    assert not (tmp_path/"tree.json").exists()
```

(Revise events log `note=f"round {n} node {node_id}"`. Fixture refs: 35 generated PNGs per set.)

- [ ] **Step 2–4: Run / implement / run** — `HARNESS_FAKE=1 pytest tests/test_pipeline.py -v`
- [ ] **Step 5: Commit** `git commit -am "feat: pipeline, revision loop, baseline"`

---

### Task 13: Viewer and Eval 7

**Files:**
- Create: `viewer/viewer.html`
- Modify: `harness/pipeline.py` (copy viewer into run dir with `trace.json` and `tree.json` inlined as `<script type="application/json">` blocks), `harness/evals.py`
- Test: `tests/test_viewer.py`

**Interfaces:**
- Produces:
  - `write_viewer(run_dir: Path) -> Path`
  - `eval7_coverage(tree: list[Node]) -> dict` → `{"options": int, "with_reason_and_scores": int, "coverage": float, "passed": coverage == 1.0}` (scores required on options of nodes that were scored: `hook.*`, `style`)
  - Viewer shows: the tree as nested expandable nodes; per option its value, reason, scores, status and status reason; images/videos inline from relative paths; a totals bar (cost, flip rate, Eval 1 result). No network requests.

- [ ] **Step 1: Write failing tests**

```python
def test_viewer_inlines_data(fake_run_dir):
    html = write_viewer(fake_run_dir).read_text()
    assert 'id="trace-data"' in html and 'id="tree-data"' in html and "http" not in html.split("<script")[0]

def test_eval7_full_coverage(complete_tree):
    assert eval7_coverage(complete_tree)["passed"]

def test_eval7_catches_missing_scores(tree_missing_scores):
    assert not eval7_coverage(tree_missing_scores)["passed"]
```

- [ ] **Step 2–4: Run / implement / run** — `pytest tests/test_viewer.py -v`; then open a fake run's `viewer.html` in a browser and click through every node.
- [ ] **Step 5: Commit** `git commit -am "feat: viewer and eval 7"`

---

### Task 14: Eval 4 blind voting sheet

**Files:**
- Modify: `harness/evals.py`
- Test: `tests/test_eval4.py`

**Interfaces:**
- Produces:
  - `make_vote_sheet(harness_piece: Path, baseline_piece: Path, out_dir: Path, seed: int) -> Path` — copies both as `clip_1`/`clip_2` in random order, writes `key.json` (kept private) and `vote.html` (two players, "which would you keep watching?" buttons, writes choices to `localStorage` and a copyable text summary)
  - `tally(votes: list[str], key_path: Path) -> dict` → `{"harness": int, "baseline": int, "n": int}`

- [ ] **Step 1: Write failing tests**

```python
def test_sheet_hides_identity(tmp_path, two_test_clips):
    make_vote_sheet(*two_test_clips, tmp_path, seed=1)
    html = (tmp_path/"vote.html").read_text()
    assert "harness" not in html.lower() and "baseline" not in html.lower()

def test_tally_uses_key(tmp_path, two_test_clips):
    make_vote_sheet(*two_test_clips, tmp_path, seed=1)
    key = json.loads((tmp_path/"key.json").read_text())
    harness_label = key["harness"]
    assert tally([harness_label, harness_label, key["baseline"]], tmp_path/"key.json") == {"harness": 2, "baseline": 1, "n": 3}
```

- [ ] **Step 2–4: Run / implement / run** — `pytest tests/test_eval4.py -v`
- [ ] **Step 5: Commit** `git commit -am "feat: eval 4 blind vote sheet"`

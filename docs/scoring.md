# Scoring model

Per-episode scores are **relative to the episode**: they rank moments within one
video. Comparing episodes is done by the cross-episode ranking (§6).

## 1. Raw score per criterion

### Explicit timestamps (`timestamps-1.1`)

Timestamp mentions are grouped into regions (window `window_seconds`, region
capped at `max_region_span_seconds`). Per region:

```
raw = weighted_authors + α·log1p(dedup_likes) + β·log1p(replies)
```

* `weighted_authors`: each author counts **once** per region, with the highest
  weight among their mentions. Mentions from index comments (more than
  `index_comment_threshold` distinct timestamps, e.g. a chapter list) weigh `1/n`.
* `dedup_likes`: per author, only their most-liked comment.
* α = `likes_weight` (0.5), β = `replies_weight` (0.25).
* Confidence: `1 − exp(−weighted_authors/2)`.
* Interval anchored on the most cited timestamp (peak):
  `[max(first, peak − anchor_before) − pre_roll, min(last, peak + anchor_after) + default_moment_seconds]`.
  Every mention of the region counts toward the score; only the interval is capped.
* **Navigation** comments ("o programa começa aos 10:08", "pula pra…") are
  dropped (`navigation_patterns`, see `analysis/text_filters.py`).

### Semantic clustering (`semantic-1.1`)

```
raw = unique_cluster_authors × match_confidence
confidence = 0.4·sim_norm + 0.3·margin_norm + 0.3·support
```

* `sim_norm = (sim − min_similarity)/(similarity_full − min_similarity)` clipped to [0,1].
* `margin` = similarity of the best window − best **non-adjacent** window
  (generic topics have a low margin); `margin_norm = margin/margin_full`.
* `support` = share of members whose own best window lies within
  `support_tolerance_seconds` of the chosen one (penalizes mixed clusters).
* Before clustering, **meta** comments (topic suggestions, "faz um react de…",
  "faltou X", long lists) and navigation comments are dropped: they talk about
  something that is not in the episode (`meta_patterns`).
* Without `sim ≥ min_similarity` and `margin ≥ min_margin` → **no match** (not a
  candidate; shown in the report as an unlocated topic).

### Collective engagement (`engagement-1.0`)

For each comment group located by timestamps or semantics:

```
raw = (a·log1p(dedup_likes) + b·log1p(reply_authors) + c·log1p(effective_participants))
      · diversity^γ
```

* `effective_participants` = inverse Simpson index `1/Σpᵢ²` over each person's
  share of contributions (comments + replies).
* `diversity = effective_participants / contributions` ∈ (0, 1].
* γ = `diversity_exponent` (0.5). A single user with 10 comments has
  `effective = 1`, `diversity = 0.1` → a strongly reduced score.

### Most Replayed (`replay-1.0`)

```
raw = (peak − median) / (1 − median)        # prominence, already in [0,1]
confidence = min(1, precise_bin_seconds / bin_width)
```

Regions = contiguous bins above `max(min_intensity, peak_quantile quantile)`.
YouTube's intensity is relative (1.0 = most replayed excerpt); it is never
treated as a viewer count.

## 2. Normalization (per video and criterion)

`normalize_scores` in `core/scoring.py`:

* `log_robust` (default for timestamps, semantic, engagement):
  `x' = log1p(x)`; reference = 95th percentile of `x'` with ≥ 10 candidates,
  otherwise the maximum; `s = min(1, x'/ref)`.
  - `log1p` compresses long-tailed distributions (one viral comment).
  - the percentile keeps a single outlier from crushing everything else.
* `identity` (replay): the value is already relative.

## 3. Consolidation

Candidates from every criterion are sorted by start time and grouped:

1. overlap ≥ `overlap_merge_ratio` of the shorter interval → same moment;
2. or distance ≤ `merge_gap_seconds`, union ≤ `max_moment_seconds` and transcript
   excerpts with similarity ≥ `topic_split_similarity` (different subjects are
   not merged by proximity alone).

Final interval: that of the strongest candidate of the **most precise** criterion
present (timestamps > semantic > engagement > replay) — not the union of all of
them, so neighboring regions do not chain into multi-minute moments — extended to
`min_moment_seconds`, cut at `max_moment_seconds`, made to include the moment's
Most Replayed peak, and snapped to transcript segment boundaries. Finally,
`edge_padding_seconds` (default 1 s) is added before the start and after the end,
clamped to `[0, video duration]`.

## 4. Combination

Per moment, each criterion's score is the **maximum** among its candidates in the group.

```
final = Σ_c w_c · s_c / Σ_{c available} w_c
```

* **Unavailable** criterion (disabled, no data, failed) → `None`: it leaves the
  numerator and the denominator; the remaining weights are renormalized keeping
  their proportions. The effective weights are recorded in every moment.
* **Available** criterion that did not identify the moment → `0`.

Initial weights (hypotheses, not truths): timestamps 35%, semantic 25%,
engagement 20%, replay 20%. `configs/local.yaml` uses replay-led weights (replay
80%). Recalibrate with `momenta evaluate` (see README).

## 5. Presentation

* **Title**: the moment's most-liked comment that describes something (≥ 3 words
  after stripping timestamps/laughter), skipping navigation, suggestions, episode
  indexes (more than 2 distinct timestamps) and comments that cite another part of
  the video. Fallbacks: the cluster label, the start of the speech.
* **Transcript excerpt**: starts 5 s before the highlighted point (timestamps
  peak), not at the start of the interval.

## 6. Cross-episode ranking (`momenta consolidate`)

Each episode's score is relative: every episode's #1 is close to 1.0, whether its
replay curve has a huge spike or is almost flat. To compare N episodes, the
ranking uses signals that mean the same in all of them:

| Signal | Formula | Reading |
|---|---|---|
| Replay share | curve area inside the interval ÷ total curve area | share of the episode's replays in the excerpt |
| Time share | moment length ÷ episode length | |
| Concentration | replay share ÷ time share | 4× = four times more replays than the length explains |
| Estimated replays | views × replay share | **estimate**: assumes replays proportional to views |
| Replay signal | `log1p(est) / max log1p(est)` over the set | absolute, log-scaled |
| Comment signal | mean of `log1p(x) / max log1p(x)` for unique authors, likes and replies | absolute, log-scaled |

```
audience = (0.7 · replay + 0.3 · comments) / (available weights)   # no curve: comments only
global   = 0.4 · in_episode_score + 0.6 · audience
```

Order: **replay highlights** (concentration ≥ 3 and share ≥ 5%) by estimated
replays; then **fill** by global score. Selection is greedy over the duration
budget: a moment that does not fit is skipped and shorter ones may still fit.
`max_moments_per_video` caps how many moments one episode contributes. Every
parameter lives under `compilation:` in the YAML.

**Duration vs. coverage.** For each budget in `checkpoints_minutes` the report
shows, besides the estimated replays covered, the *share of the ranking* the
compilation holds. The global score splits into three parts that add up to it:

```
episode part  = 0.4 · in_episode_score
replay part   = 0.6 · 0.7 · replay        # 0 when the episode has no curve
comments part = 0.6 · 0.3 · comments      # 0.6 · comments when it has none
```

Each column is `Σ part over the selected moments ÷ Σ part over all candidate
moments`; **total** is the same ratio for the whole global score (so it is a mix
of the three, weighted by how much each part contributes across the set).

Limitations: the curve has ~100 bins (≈ 30–40 s each in a 1 h episode), so the
share of short moments is approximated by proportional overlap; and the
"replays ∝ views" assumption holds best between episodes of the same channel and
format. Recently published videos have no curve yet (it usually appears after
about a week); they compete on comments and the in-episode score only.

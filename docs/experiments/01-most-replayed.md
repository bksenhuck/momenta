# Experiment 01 — Most Replayed

**Question:** can we get the "Most Replayed" curve of public videos without
authentication and without circumventing restrictions?

**Method:** `yt-dlp` in metadata-only mode (`download=False`), which reads the
public JSON that the watch page sends. No media is downloaded.

## Results (2026-12-01, yt-dlp 2026.11.23)

| Video | Length | Points | Bin width | Time |
|---|---|---|---|---|
| `Alu3RKnbqc0` (Inteligência Ltda.) | 2h31 | 100 | ~91 s | ~1.5 s |
| `79xnOgGfrGU` (Cá Entre Nós) | 1h04 | 100 | ~38 s | 1.35 s |
| `Tq5ctdXE3EQ` (De Sola a Dez) | 56 min | 100 | ~34 s | 1.49 s |

* Structure: a list of `{start_time, end_time, value}` with `value` ∈ [0, 1]
  normalized by the video's peak (the maximum is always 1.0).
* All three videos had the curve; new or low-audience videos may not have it
  (later confirmed: episodes less than ~1 week old had no curve).
* The same call exposes automatic caption tracks (`pt-orig`).

## Conclusions and limitations

* **Feasible, but unofficial.** The data does not exist in the YouTube Data API
  v3. It depends on the page's internal structure — it can break without notice
  when YouTube changes the player or yt-dlp changes its extraction.
* **Coarse, fixed resolution.** 100 bins per video → in a 2.5 h episode each
  point covers ~90 s. Good for locating *regions*, not precise peaks. That is why
  the criterion's confidence drops with the bin width, and consolidation uses the
  interval of more precise criteria when present.
* **Relative signal.** Directly comparable only within the same video; the
  cross-episode ranking uses an estimate (views × share of the curve).
* **Opening peak.** The start of a video tends to have high intensity for trivial
  reasons → `ignore_first_seconds`.
* **Terms of use.** Automated access to the public page may conflict with
  YouTube's Terms of Service. Decision in ADR 0004: isolated module, off by
  default, low volume (one request per video, saved locally).

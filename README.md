# Momenta

Finds the most relevant moments of YouTube podcast episodes by combining four
independent audience signals:

| Criterion | Signal | Source |
|---|---|---|
| **Timestamps** | comments that cite `12:45`, `1:02:10`… | YouTube Data API v3 |
| **Semantic** | groups of comments about the same subject, located in the transcript | API + transcript + embeddings |
| **Engagement** | likes, replies and participant diversity in those groups | API |
| **Most Replayed** | peaks of the most replayed excerpts curve | public page (opt-in) |

Each moment comes with an interval, a direct link, a transcript excerpt, per-criterion
scores, a final score and a justification, in **HTML**, **JSON** and **CSV**.

## Installation

Requirements: Python ≥ 3.12, `ffmpeg` (to transcribe audio), optional NVIDIA GPU.

```bash
python -m venv .venv
source .venv/bin/activate            # fish: source .venv/bin/activate.fish
pip install -e ".[all,dev]"

cp .env.example .env                 # set MOMENTA_YOUTUBE_API_KEY
momenta doctor                       # checks the key, ffmpeg, GPU and dependencies
```

API key: Google Cloud Console → *APIs & Services* → enable **YouTube Data
API v3** → *Credentials* → *API key*.

## Usage

```bash
# full pipeline for the 5 most recent episodes of a channel
momenta analyze --channel-id UCXXXXXXXXXXXX --limit 5

# specific videos (ID or URL)
momenta analyze --video-id https://www.youtube.com/watch?v=Tq5ctdXE3EQ

# every episode of a playlist (ID or URL), then the cross-episode report
# in reports/consolidated/playlist_<title>_<id>/ (--limit caps the episodes)
momenta analyze --playlist "https://youtube.com/playlist?list=PL..."

# options
momenta analyze -c UC... --force               # recompute analyses (never touches YouTube)
momenta analyze -c UC... --refresh             # fetch episodes, comments and replay again
momenta analyze -c UC... --skip-transcription  # do not create new transcripts
momenta analyze -c UC... --heatmap             # turn Most Replayed on (opt-in)
momenta analyze -c UC... --skip-heatmap
momenta analyze -c UC... --output html         # html | json | csv | all
momenta analyze -c UC... --verbose
```

Reports go to `reports/`, grouped by channel, one folder per episode:

```
reports/
  index.html                                      all channels and compilations
  <channel>_<channel_id>/
    index.html                                    the channel's episodes (cumulative)
    moments.csv                                   moments of every episode
    episodes/<YYYY-MM-DD>_<title>_<video_id>/
      report.html · report.json · moments.csv
  consolidated/<name>/                            best moments across N episodes
    report.html · report.json · moments.csv
```

### Best moments across episodes

With 2+ episodes, `analyze` also writes the cross-episode report. To build it
from the saved results only (no API calls at all):

```bash
momenta consolidate -c UC... -n 10 --target-minutes 20
momenta consolidate -v ID1 -v ID2 -v ID3 --name best-of-november
momenta consolidate -p "https://youtube.com/playlist?list=PL..."  # lists the playlist (API)
```

Order of the final cut:

1. **Replay highlights**: excerpts with ≥ 3× more replays than their length
   explains and ≥ 5% of the episode's replays, ordered by **estimated replays**
   (views × share of the curve). A strong peak in a smaller episode can beat a
   weak peak in a bigger one.
2. **Fill**: every other moment, by the global score (40% in-episode score + 60%
   audience: replays and comments in absolute numbers, log-scaled).
3. Moments are taken in that order while they fit in the budget (`--target-minutes`);
   the "Duration vs. coverage" table shows the cut length and the share of replays
   covered for 5, 10, 15, 20, 30, 45 and 60 minutes.

The Most Replayed curve is normalized per video (peak = 1): YouTube gives its
shape, not counts. That is why "estimated replays" is an estimate. Recently
published videos have no curve yet; a saved "no curve" answer is fetched again
after 24 h (`replay.retry_missing_after_hours`). Details in `docs/scoring.md` §6.

### External data cache

Every step saves its result to `data/videos/<video_id>/<step>.json`
(metadata, comments, transcript, heatmap, timestamps, semantic, engagement,
replay, moments). YouTube data is fetched **only once**; later runs read the
files. Only `--refresh` goes back to YouTube, and `--force` only recomputes the
analyses. SQLite (`data/momenta.sqlite`) holds only the channel/episode index
and the run history.

### Replay-led ranking

`configs/local.yaml` uses weights replay 80% · timestamps 10% · semantic 5% ·
engagement 5%: replay peaks order the moments and comments refine the interval,
provide the title/justification and break ties. Without a replay curve, the
weights are renormalized and comments rank on their own.

### Single steps

Every analysis reads already persisted data — none of them calls YouTube.

```bash
momenta collect -c UC... -n 5          # metadata + comments + replies
momenta transcribe -c UC...            # transcripts
momenta analyze-timestamps -v VIDEO_ID
momenta analyze-semantic   -v VIDEO_ID
momenta analyze-engagement -v VIDEO_ID
momenta analyze-replay     -v VIDEO_ID --heatmap
momenta aggregate -c UC...             # recombine (e.g. after changing weights)
momenta report -c UC... -o all
momenta consolidate -c UC...           # best moments across episodes
momenta status -c UC...                # steps completed / cached / failed
```

### Transcripts

By default Momenta **does not download audio from YouTube**. Sources, in order
(ADR 0003):

1. `data/transcripts/<video_id>.vtt|srt|json` — a transcript you have.
2. `data/audio/<video_id>.mp3|m4a|wav|…` — audio you have; transcribed locally
   with faster-whisper `large-v3` (RTF ≈ 0.13 on an RTX 5070). **Opt-in**:
   `transcription.download_audio: true` downloads the audio-only stream with
   yt-dlp when no file exists (deleted after transcription unless `keep_audio: true`).
   This conflicts with YouTube's Terms of Service — see ADR 0003.
3. Public YouTube captions — **opt-in**: `transcription.enable_youtube_captions: true`.

To replace saved transcripts (e.g. captions) with Whisper:
`momenta transcribe --playlist URL --force`, then `momenta analyze --playlist URL`.

Without a transcript, the semantic criterion is unavailable and its weight is
redistributed among the others (recorded in the report).

## Configuration

* `.env` — secrets and paths (`MOMENTA_YOUTUBE_API_KEY`, `MOMENTA_DATA_DIR`,
  `MOMENTA_CONFIG`, `MOMENTA_LOG_FORMAT=json` …). See `.env.example`.
* `configs/default.yaml` — weights, windows, thresholds, models. Use another file
  with `--config` or `MOMENTA_CONFIG` (e.g. `configs/local.yaml`).

Initial weights: timestamps 35% · semantic 25% · engagement 20% · replay 20%.
Changing weights reruns only the ranking (`momenta aggregate`).

## Calibration (phase 10)

Label ≥ 5 episodes by hand and run:

```yaml
# labels.yaml
videos:
  Tq5ctdXE3EQ:
    - {start: "30:50", end: "32:05", note: "best joke"}
```

```bash
momenta evaluate labels.yaml --k 5
```

Shows precision@k, recall@k and hit@1 for the configured weights, uniform
weights, each criterion alone and each criterion removed — without recomputing
anything.

## Development

```bash
pytest                         # fast, no network/GPU (~180 tests)
pytest -m network              # real API (needs the key) and yt-dlp
pytest -m "slow or gpu"        # real models
ruff check . && ruff format --check . && mypy
```

Test layout: `unit/` (rules), `integration/` (simulated API, storage,
pipeline), `contract/` (port invariants), `e2e/` (channel → reports + CLI).

## Documentation

* [Architecture](docs/architecture.md) · [Scoring](docs/scoring.md) ·
  [Collection and limitations](docs/youtube-collection.md)
* [Phase 0 — experiments](docs/experiments/README.md)
* [Decisions (ADRs)](docs/decisions/)

## Known limitations

* The API does not return every comment; `order=relevance` favors popular ones.
* Most Replayed and public captions depend on an unofficial source (opt-in), and
  the curve has a resolution of ~duration/100.
* Clustering short comments is noisy (see experiment 03b); low-confidence matches
  are never forced.
* Weights and thresholds are initial hypotheses until calibrated on real episodes.

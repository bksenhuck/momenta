# YouTube collection: costs and limitations

## Calls and quota (YouTube Data API v3)

| Call | Use | Cost |
|---|---|---|
| `channels.list` | the channel's uploads playlist | 1 |
| `playlistItems.list` | video ids (50/page) | 1/page |
| `videos.list` | metadata, duration, privacy (50 ids/call) | 1 |
| `commentThreads.list` | comments + up to 5 replies (100/page) | 1/page |
| `comments.list?parentId=` | remaining replies (100/page) | 1/page |

Default daily quota: 10,000 units. Estimate per episode with 2,000 threads and
200 threads with extra replies: ~20 + ~200 ≈ 220 units. The local budget
(`collection.quota_budget`) stops collection before the limit is exceeded.

## Cache (one request per piece of data)

| Data | Fetched when |
|---|---|
| the channel's episodes | the first time, or when more episodes are requested than were ever fetched |
| video metadata, channel name | missing locally |
| comments + replies | missing locally (or `refresh_after_hours` expired) |
| captions | missing locally |
| Most Replayed | missing locally, or a saved "no curve yet" answer older than `replay.retry_missing_after_hours` |

`--refresh` forces a new fetch; `--force` never calls YouTube.

## Known limitations

* **Non-exhaustive sample.** The API does not guarantee every comment. Comments
  held for review, marked as spam or from removed accounts do not show up.
* **Relevance order is biased.** With `order=relevance` (default) the API favors
  popular comments — good for this use case (collective interest), but not an
  unbiased sample. Use `comment_order: time` for chronological samples.
* **Collection cap.** `max_comments_per_video` truncates collection; the report
  flags it.
* **Replies.** `commentThreads` embeds at most 5 replies; the rest require
  `comments.list` (capped by `max_reply_threads_per_video`, prioritizing threads
  with more replies).
* **Author identity.** Uses `authorChannelId`; when missing, the display name
  (worse for deduplication).
* **Disabled comments**, **private/removed** videos and **live streams** are
  handled explicitly (the pipeline does not fail).
* **Transcripts.** `captions.download` requires OAuth from the video owner — not
  viable for third-party channels. See ADR 0003.
* **Most Replayed** appears only once a video has enough views (in practice,
  about a week after publishing). Not in the official API; see ADR 0004.

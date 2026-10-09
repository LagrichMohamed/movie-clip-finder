# Architecture

Implements `docs/ARCHITECTURE.md`. The pre-redesign build log is archived in
`docs/HISTORY_pre_redesign.md`.

## Flow

```
narration.txt --create_beats (1 request, first run only)--> narration_beats
sources (video + subtitles [+ transcript]) --> subtitle_entries (SQLite)

for each source:                       # ONE request per source
    synchronize_beats_batch(all beats being synced, full subtitle track
                            [+ transcript], max candidates)  -> candidates per beat
    resolve_overlaps(...)              # footage appears once; cap at candidates_per_beat
    classify confidence -> status; persist candidates; append sync_runs row

extract: candidates -> FFmpeg clips -> clips/beat_NNN/, clips_all/, manifest.json
```

A full sync costs `1 + number_of_sources` AI requests regardless of beat count.

## Modules

| Path | Responsibility |
|---|---|
| `main.py` | CLI (+ interactive menu). Thin: resolves project/provider, calls the modules below. |
| `app/project/manager.py` | Project folders, `project.yaml`, `sources/source_NNN/source.yaml`, narration. Videos/subtitles are referenced by path, never copied. |
| `app/config/simple_yaml.py` | Minimal YAML subset reader/writer (no PyYAML dependency). |
| `app/database/` | Per-project SQLite (`analysis/project.db`): sources, subtitle_entries (+FTS), narration_beats, search_candidates, clips, sync_runs (append-only audit log). |
| `app/subtitles/srt_parser.py` | SRT and WebVTT parsing. |
| `app/subtitles/sync.py` | Subtitle offset analysis (`sync-offset`). |
| `app/ai/provider.py` | `AIProvider`: `create_beats`, `synchronize_beats_batch`. |
| `app/ai/openai_compatible.py` | OpenAI-compatible adapter (Gemini, Groq, Ollama), prompts, strict response validation. |
| `app/ai/presets.py` | `--preset gemini|groq|ollama` shortcuts. |
| `app/net/retry.py` | 429/503 backoff honoring `Retry-After`; error text without secrets. |
| `app/sync/engine.py` | Orchestration: batching, status classification, isolation, re-run modes. |
| `app/sync/overlap.py` | Footage-never-repeats resolution (pure functions). |
| `app/extraction/ffmpeg_extractor.py` | FFmpeg cutting; video re-encoded in `accurate` mode, audio always copied. |
| `app/pipeline/export.py` | Clip export, `manifest.json`, `clips_all/` flatten pass. |
| `app/media/probe.py` | ffprobe metadata. |

Present but not on the main path: `app/sync/context.py` (context windows),
`app/subtitles/{subdl,local}_provider.py` (subtitle fetching),
`app/embeddings/` (embedding provider), `app/scenes/` (OpenCV scene detector,
optional `[scenes]` extra). They are tested and self-contained; nothing in
the CLI uses them.

## Decisions worth knowing

- **Batching.** Free tiers limit requests/day, not tokens, so all beats go in one
  request per source with the full subtitle track as context.
- **Always a guess.** The prompt tells the model to return its best candidate
  per beat with an honest low confidence rather than nothing. `unmatched` now
  means "the source had no usable content", not "weak match". Validation of the
  response shape stays strict; a beat the model omits is treated as zero
  candidates for that beat only, not a failure of the batch.
- **Overlaps.** Gemini is told footage must not repeat; `overlap.py` enforces it:
  higher-confidence beat keeps the footage (ties: earlier beat), the other
  switches to a non-overlapping candidate; with no alternative the best
  candidate is trimmed to its non-overlapping part (>= `min_clip_seconds`), else
  kept and flagged in its `reason`. Per source only. Partial re-syncs treat other
  beats' stored clips as already claimed.
- **Candidates per beat** is `sync.candidates_per_beat` in `project.yaml`
  (default 3). The model is asked for 2 extra as headroom for dropped overlaps.
- **Isolation.** A provider failure for one source is recorded as `error` for that
  source's beats and never stops the others. One bad clip never aborts an export.
- **Audio is never re-encoded** unless `--allow-audio-reencode` is passed.
- **Secrets.** API keys are read from environment variables; only the variable
  name is stored in `project.yaml`. Error messages redact keys.

## Known gaps

- `--window-seconds/--overlap-seconds` are accepted by `sync` but unused
  (full-track context replaced windowing).
- Free-tier model names in `app/ai/presets.py` change over time; override with
  `--model`.

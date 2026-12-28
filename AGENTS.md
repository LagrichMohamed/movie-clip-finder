# Development rules

For anyone changing this code, human or AI agent.

This project is a local movie clip-finding application. It finds candidate
source footage matching an English voiceover script; it does NOT edit,
crop, caption, or otherwise produce a finished video.

## Hard rules

- Never implement automatic final video editing unless explicitly requested.
- Do not crop, resize, or otherwise alter source video during extraction.
- Do not add narration, subtitles, music, or visual effects during extraction.
- Use FFmpeg for all media operations; do not implement video decoding directly.
- Keep every external integration (subtitle providers, AI providers, embedding
  models) behind an interface/adapter. No hardcoded vendor lock-in.
- Do not hardcode API keys. Use `*_api_key_env` settings pointing at
  environment variables.
- Prefer local/free solutions where they meet the required quality
  ("free-first": free local > free API > low-cost API > paid API").
- All timestamps are stored/handled internally as floating-point seconds.
  Human-readable formatting happens only at presentation time.
- Never discard the original (relevant/un-padded) timestamp range when
  padding is applied — keep both in the manifest.
- Never silently modify subtitle offsets — store corrections separately
  from the original values.
- Every exported clip must carry manifest metadata describing its source,
  reason, and confidence.
- Write tests for all timestamp/padding calculations before adding
  AI-dependent features on top of them.
- Any optional enhancement layer built on an external network call
  (an AI provider, an embedding provider, a subtitle provider, a future
  vision model) must never be able to crash or lose results from the
  core, network-free pipeline (parsing, timestamp math, keyword search,
  FFmpeg extraction) it sits alongside. Catch the provider's own error
  type at the boundary, degrade gracefully with a clear warning, and
  keep whatever results were already gathered rather than losing them to
  an unrelated failure.
- The system proposes candidates; it never claims "this is the final edit."
  Multiple candidates > one confident guess.
- The software makes no legal/copyright determinations (e.g. no "this is
  fair use" claims). It processes media the user supplies.

## Working style for agents

- Implement one module at a time. Run tests. Don't modify unrelated files.
- Prefer editing/extending existing interfaces over introducing new ones.
- If a design choice isn't settled in docs/ARCHITECTURE.md, don't lock it in
  silently — flag it.

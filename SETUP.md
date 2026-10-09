# SETUP.md — Getting Movie Clip Finder Running (Multi-Source Redesign)

This is a complete, start-to-finish guide for the current (multi-source,
AI-driven synchronization) version of the project — see `docs/ARCHITECTURE.md`
for the full design and `docs/ARCHITECTURE.md` for implementation notes.

**This redesign replaced the earlier single-movie version entirely — there
is no migration path from old projects.** If you have a project made with
an earlier version of this tool, it will not work with this version;
create a new project as described below.

---

## 1. Prerequisites

| Requirement | Why | Notes |
|---|---|---|
| Python 3.11+ | Runs the whole application | Tested on 3.12 |
| FFmpeg + ffprobe | Clip extraction and video probing | Must be on PATH |
| A free AI provider account | Narration beat-splitting + synchronization | Gemini recommended (free tier, OpenAI-compatible API) |
| opencv-python + numpy | *Optional* — only for the standalone scene-detector utility, not wired into the main pipeline | `pip install -e ".[scenes]"` if you want it |

No database server, no Docker, no local GPU/ML model required. SQLite
(bundled with Python) is used per-project.

---

## 2. Install Python and FFmpeg

### Windows 11
1. Python: install from https://www.python.org/downloads/windows/, check
   "Add python.exe to PATH".
2. FFmpeg: download a build from
   https://github.com/BtbN/FFmpeg-Builds/releases
   (`ffmpeg-master-latest-win64-gpl.zip`), extract to e.g. `C:\ffmpeg\`,
   add `C:\ffmpeg\bin` to your PATH (Windows Search → "Edit the system
   environment variables" → Environment Variables → `Path` → New).
3. Open a **new** terminal and verify:
   ```
   python --version
   ffmpeg -version
   ffprobe -version
   ```

### macOS
```bash
brew install python@3.12 ffmpeg
```

### Linux
```bash
sudo apt install python3 python3-venv ffmpeg   # Debian/Ubuntu
```

---

## 3. Get the project and install it

Unzip the project into a working folder, then from inside it:

### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```
If PowerShell blocks the activation script:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

This installs `pytest` (for the test suite) and nothing else by default —
the core tool has no required third-party runtime dependencies. If you
also want the optional scene-detector utility:
```bash
pip install -e ".[scenes]"
```

---

## 4. Get a free AI provider API key

The project is built around free hosted APIs first (local models are
supported but intentionally secondary — see `app/ai/presets.py`).

### Recommended: Google Gemini (free tier, chat + embeddings + vision)
1. Go to https://aistudio.google.com/apikey and create a free API key.
2. Set it as an environment variable:
   - Windows (persists across terminals): `setx GEMINI_API_KEY "your-key-here"` then open a **new** terminal.
   - macOS/Linux: `export GEMINI_API_KEY=your-key-here` (add to your shell profile to persist it).
3. Use `--preset gemini` on any command that needs AI (or set it once via
   `config`, see step 8 below).

### Alternative: Groq (free tier, chat only — fast inference)
```bash
# Windows: setx GROQ_API_KEY "your-key-here"
# macOS/Linux: export GROQ_API_KEY=your-key-here
```
Use `--preset groq`. Groq has no embedding model in this project's
preset list — not needed for the current pipeline, which doesn't require
embeddings (see `docs/ARCHITECTURE.md`'s "Redesign" section).

### Optional / lowest priority: local Ollama
Only if you have hardware that can run local models. Install from
https://ollama.com, `ollama pull llama3.1`, then use `--preset ollama`
(no API key needed). Not required or recommended by default.

---

## 5. Run the test suite

```bash
pytest tests/ -v
```

Expect everything to pass except nothing — a few test files use `print("SKIP ...")`
and return early if `ffmpeg`/`ffprobe` aren't on PATH, rather than failing;
if you installed FFmpeg per step 2, those run for real too.

**Please run this and send me the output** (or better, use the full
verification script in step 9, which captures this plus a real end-to-end
run into one report file).

---

## 6. The project folder structure

```
projects/<name>/
    project.yaml           - provider, extraction and candidates-per-beat defaults
    narration/
        narration.txt      - your English voiceover script
    sources/
        source_001/
            source.yaml      - this source's video/subtitles/transcript paths
        source_002/
            source.yaml
    analysis/
        project.db           - SQLite: sources, beats, candidates, sync history
    clips/
        beat_001/
            source_001_candidate_01.mp4
    clips_all/                - flat copy of every exported clip (for editing)
    manifest.json
```

Video/subtitle/transcript files are **referenced by path, not copied** —
keep your source movies wherever they already are.

---

## 7. Full walkthrough

```bash
# 1. Create the project
python main.py project create lighthouse_short_001

# 2. Register one or more video sources (repeat per source)
python main.py source add --project lighthouse_short_001 \
    --video "C:\movies\The Last Lighthouse.mkv" \
    --subtitles "C:\movies\httyd.en.srt" \
    --name "The Last Lighthouse"

python main.py source add --project lighthouse_short_001 \
    --video "C:\movies\The Last Lighthouse 2.mkv" \
    --subtitles "C:\movies\httyd2.en.srt" \
    --transcript "C:\movies\httyd2_script.txt" \
    --name "The Last Lighthouse 2"

# List what's registered
python main.py source list --project lighthouse_short_001

# 3. Set your narration script
python main.py narration set --project lighthouse_short_001 my_script.txt

# 4. Synchronize: generates beats (first run only, unless --regenerate-beats)
#    and finds timestamp candidates in every registered source
python main.py sync --project lighthouse_short_001 --preset gemini

# 5. Check how it went
python main.py check-match --project lighthouse_short_001
python main.py status --project lighthouse_short_001

# Debug one specific beat in detail (every candidate, every source, full
# sync-attempt history):
python main.py inspect --project lighthouse_short_001 --beat 3

# 6. Re-sync only what needs it (after fixing something, or trying a
#    different/better model)
python main.py sync --project lighthouse_short_001 --preset gemini --mode unmatched-only
python main.py sync --project lighthouse_short_001 --preset gemini --mode low-confidence-only

# Re-sync just one beat
python main.py sync --project lighthouse_short_001 --preset gemini --beat 3

# 7. Export clips once you're happy with the matches
python main.py extract --project lighthouse_short_001

# -> clips land in projects/lighthouse_short_001/clips/beat_NNN/source_NNN_candidate_NN.mp4
# -> AND a flat copy of everything lands in projects/lighthouse_short_001/clips_all/
#    for easy drag-and-drop into your editor
# -> manifest.json at the project root records every clip's narration,
#    source, timestamps, and confidence
```

If a folder/flag is ambiguous (e.g. you have more than one project and
omit `--project`), the tool will tell you exactly what to add rather than
guessing.

---

## 8. How many API requests does `sync` actually use?

**One request per source, covering every beat being synced at once** - not
one request per beat. A project with 10 beats and 2 sources makes **2
requests** for a full sync (plus 1 more the very first time, to split
your narration into beats) - not 20+. This matters a lot on a free-tier
daily request quota.

```
python main.py sync --project my_project --preset gemini
```
prints each call it's about to make:
```
Generating beats from narration via gemini (gemini-3.8-flash)...
Generated 8 beat(s).
Synchronizing against 2 source(s), mode=all...
```
That's 1 (beats) + 2 (one per source) = **3 requests total**, regardless
of whether you have 8 beats or 80.

Re-running with `--mode unmatched-only` or `--mode low-confidence-only`
only includes the beats that still need it in each source's request, so
a partial re-sync costs less than the original full one, not more.

**Every beat gets at least one match, even a weak one.** The model is
instructed to always offer its best available guess for every beat
rather than returning nothing when it's unsure - a genuinely empty
result (status `unmatched`) should now be rare, reserved for a source
with no usable subtitle content at all. A weak guess still shows up
clearly: `check-match` and `inspect` both show the real confidence score
and status (`matched` / `partial` / `low_confidence`) for every
candidate, so a 0.15-confidence "best we could do" clip is never
mistaken for a strong match - you can see exactly how confident it was
before deciding whether to use it.

**Candidates per beat is a project setting** (default 3). Each beat gets
up to that many candidate clips per source, best confidence first:

```bash
python main.py config --project my_project --candidates-per-beat 2   # save it for this project
python main.py sync   --project my_project --candidates-per-beat 5   # one-off override for this run
```

The model is asked for a couple more than you want (so there are spares
when some get dropped for overlapping), then the list is cut to your
number. `extract` exports every kept candidate as its own file
(`source_001_candidate_01.mp4`, `_candidate_02.mp4`, ...). To export only
the best few per beat across all sources:

```bash
python main.py extract --project my_project --top 1
```

**Footage never repeats.** If two beats match the same stretch of the
same video, one keeps it and the other switches to a different candidate.
Gemini is told this in the prompt, and the code enforces it regardless,
since the model won't always comply:

- The more confident match keeps the footage. A weak guess never takes a
  strong match's clip just because its beat comes first. On a tie, the
  earlier beat keeps it and the later beat switches.
- If a beat has no non-overlapping candidate at all, it still gets a clip
  (every beat must have one): its best candidate is trimmed to the part
  that doesn't repeat used footage, as long as that part is at least
  `min_clip_seconds` long (default 1.5s). If even that is too short, the
  candidate is kept untrimmed and its reason says it overlaps another
  beat, so you'll see it in `inspect`.
- Overlap is only checked within the same source - different videos are
  different timelines.
- Re-syncing a few beats (`--mode unmatched-only`, `--beat N`) never
  collides with the clips the other beats already have.

## 9. Managing settings with `config`

```bash
# Show current project settings
python main.py config --project lighthouse_short_001

# Set your preferred provider once, so you don't need --preset on every command
python main.py config --project lighthouse_short_001 --provider-preset gemini --api-key-env GEMINI_API_KEY

# Adjust extraction and candidate defaults
python main.py config --project lighthouse_short_001 --padding-before 1.5 --padding-after 1.5
python main.py config --project lighthouse_short_001 --candidates-per-beat 3 --min-clip-seconds 1.5
```

API keys are **never** written to `project.yaml` — only the *name* of the
environment variable to read the key from.

---

## 10. Subtitle sync correction (if a subtitle track is out of sync)

```bash
# Dry run: just show what a correction would look like
python main.py sync-offset --project lighthouse_short_001 --source source_001 --anchor "4362.5,4364.3"

# Apply it once confident (needs at least 2 anchors to also catch frame-rate drift)
python main.py sync-offset --project lighthouse_short_001 --source source_001 \
    --anchor "4362.5,4364.3" --anchor "18500.0,18502.1" --apply
```

---

## 11. Interactive mode

Run with no arguments for a guided menu:
```bash
python main.py
```

---

## 12. Generic utilities (no project needed)

```bash
# Manually extract one clip from any file by explicit timestamps
python main.py extract-raw movie.mkv 00:41:12,300 00:41:18,700 clip.mp4

# Keyword-search any .srt/.vtt file directly
python main.py search-srt movie.srt Mara Bram
```

---

## 13. Full verification script (recommended — minimizes back-and-forth)

Rather than running commands one at a time and reporting results
piecemeal, run the full verification script described in the project
handoff notes. It runs the test suite, builds a real synthetic project
end to end (synthetic video + subtitles, no real movie needed), and
writes everything — pytest output, FFmpeg/ffprobe checks, the full CLI
walkthrough, and any errors — into one `verification_report.txt` file.
Send that one file back for review instead of pasting terminal output.

---

## 14. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `ffmpeg was not found on PATH` | FFmpeg's `bin/` folder isn't on PATH, or you opened your terminal before adding it. |
| `no such module: fts5` | Rare — your Python build lacks SQLite FTS5. Reinstall Python from python.org. |
| `ModuleNotFoundError: No module named 'app'` | Run `python main.py ...` from inside the project root, with the virtualenv activated. |
| `ERROR: no --project given and multiple projects exist` | Pass `--project NAME` explicitly. |
| `sync` fails immediately with an API error | Check your API key env var is actually set in *this* terminal session (`echo $GEMINI_API_KEY` / `echo %GEMINI_API_KEY%`), and that you opened a new terminal after setting it. |
| A beat stays `unmatched` after `sync` | Check `inspect --beat N` — it shows the full sync-attempt history including any error messages. A genuinely absent scene in your sources is also a valid, honest `unmatched` result, not a bug. |
| `pip install -e ".[dev]"` fails | Confirm Python is 3.11+ and the virtualenv is activated. |

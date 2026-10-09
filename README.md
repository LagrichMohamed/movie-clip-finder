# Movie Clip Finder

Finds the footage for a voiceover. You give it a narration script and one
or more movies (with subtitles, and optionally a transcript); it finds
where each moment of the narration happens in the footage and exports
those clips, untouched, ready to drag into your editor. It does not edit,
crop, caption, or assemble anything - that part stays yours.

```
narration  -->  beats  -->  AI matches each beat to timestamps  -->  clips
                            (one request per source, all beats at once)
```

## Quick start

```bash
pip install -e ".[dev]"
export GEMINI_API_KEY=your-free-key        # https://aistudio.google.com/apikey

python main.py project create my_short
python main.py source add --project my_short --video movie.mkv --subtitles movie.srt --name "My Movie"
python main.py narration set --project my_short narration.txt
python main.py sync --project my_short --preset gemini
python main.py check-match --project my_short
python main.py extract --project my_short
```

Clips land in `projects/my_short/clips/beat_NNN/` (organized by beat) and
`projects/my_short/clips_all/` (one flat folder with everything, for
editing). `manifest.json` records every clip's narration, timestamps and
confidence. Full setup, every command, and troubleshooting are in
[SETUP.md](SETUP.md).

## What it does

- **Multiple sources per project.** Register several movies; every beat is
  matched against all of them.
- **Few API requests.** One request per source covers every beat at once, so
  a full sync is 1 + (number of sources) requests however long the script is.
  Built for free-tier quotas.
- **Every beat gets a clip.** The model always offers its best guess, with an
  honest confidence score, instead of leaving a gap. Weak guesses are labeled
  `low_confidence` so you can see exactly how sure it was.
- **Several candidates per beat**, best first. How many is a project setting
  (`config --candidates-per-beat N`, default 3); `extract --top N` exports
  only the best N per beat.
- **Footage never repeats.** Overlapping matches across beats are resolved:
  the stronger match keeps the footage, the other beat switches candidates.
- **Original quality.** Video is cut frame-accurately; audio is copied, never
  re-encoded.
- **Re-run only what needs it.** `sync --mode unmatched-only` /
  `low-confidence-only` / `--beat N`. Every attempt is kept in the sync history
  (`inspect --beat N`).
- **Free-first.** Works with Gemini or Groq free tiers; local Ollama is
  supported but optional.

## Docs

- [SETUP.md](SETUP.md) - install, commands, settings, troubleshooting
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) - how it's built
- `python verify_installation.py` - runs the tests plus a full synthetic
  end-to-end project and writes `verification_report.txt`

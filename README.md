# Movie Clip Finder

Finds the footage for a voiceover. Give it your script and a video with
subtitles. It finds where each line of the script happens in the video, then
cuts those clips so you can drop them into your editor.

It works on films, podcasts, interviews, lectures: any video with subtitles.

![Six script lines matched to moments in a film](docs/images/script-to-clips.png)

<sub>The bundled example film. Your scores will vary with the AI model.</sub>

[Watch the explainer (1 min, with music)](docs/movie-clip-finder.mp4)

## Try it

You need Python 3.11+, [FFmpeg](https://ffmpeg.org/download.html) and a free
[Gemini API key](https://aistudio.google.com/apikey). A short example film is
included, so you don't need one of your own.

```bash
git clone https://github.com/LagrichMohamed/movie-clip-finder.git
cd movie-clip-finder

export GEMINI_API_KEY=your-key        # PowerShell: $env:GEMINI_API_KEY="your-key"

python main.py project create lighthouse
python main.py source add --project lighthouse --name "The Last Lighthouse" --video examples/the-last-lighthouse/the-last-lighthouse.mp4 --subtitles examples/the-last-lighthouse/the-last-lighthouse.srt
python main.py narration set --project lighthouse examples/the-last-lighthouse/narration.txt
python main.py sync --project lighthouse --preset gemini
python main.py extract --project lighthouse
```

The clips land in `projects/lighthouse/clips_all/`, named by the line they
belong to. `manifest.json` lists the time range and confidence of each one.

Running `python main.py` on its own opens a menu instead.

## How it works

1. **Split.** The AI cuts your script into beats, one for each thing that
   happens on screen.
2. **Match.** It reads the film's subtitles and finds the moment that fits each
   beat, by meaning rather than by matching words.
3. **Check.** Every match gets a confidence score and a reason. Weak guesses are
   marked `low_confidence`, so you know which ones to look at.
4. **Cut.** FFmpeg cuts the clips at the original resolution and copies the
   sound as it is.

## Good to know

- **Add a transcript for better matches.** It's optional. Subtitles only hold what
  is said, while a transcript or screenplay can also say who is speaking and what
  is happening. Add it with `--transcript file.txt` on `source add`.
- **You need an AI key, and a free one is enough.** Get it from Google Gemini or
  Groq. A local Ollama model needs no key.
- **Several videos at once.** Add as many as you like. Every beat is checked
  against all of them.
- **Easy on free quotas.** The first run costs one request for the script and one
  for each film, however long the script is.
- **No repeats.** Two beats don't share the same footage when there is another
  match to use.
- **Your files stay on your computer.** Only the script and the subtitles (plus
  a transcript, if you add one) go to the AI provider. The video never does.
- **Other providers.** Any API that speaks the OpenAI format works too.
- **No Python packages to install.** It only uses the standard library.

It works from subtitles, so it can't find a moment that nobody talks about. It
also doesn't edit, crop or caption anything. That part stays yours.

## More

- [SETUP.md](SETUP.md): installation, every command, settings, troubleshooting
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the code is organised
- [AGENTS.md](AGENTS.md): the rules to follow when changing the code

Tests: `pip install -e ".[dev]"` then `python -m pytest`.

## License

[MIT](LICENSE)

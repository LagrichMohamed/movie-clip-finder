#!/usr/bin/env python3
"""
End-to-end verification script for Movie Clip Finder (multi-source).
Run this after `pip install -e ".[dev]"`:

    python verify_installation.py

It writes a single detailed report to verification_report.txt in the
current directory, handy to attach to a bug report. Nothing here requires a real movie file; a synthetic test video
is generated with FFmpeg. If a GEMINI_API_KEY or GROQ_API_KEY environment
variable is set, it also runs one real AI synchronization call to
confirm connectivity; otherwise that section is skipped and clearly
marked as skipped (not a failure).

This script does not modify anything outside a temporary working
directory it creates and cleans up at the end.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

REPORT_PATH = Path("verification_report.txt")
PROJECT_ROOT = Path(__file__).parent.resolve()

report_lines: list[str] = []


def log(line: str = "") -> None:
    print(line)
    report_lines.append(line)


def section(title: str) -> None:
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


def run(cmd: list[str], *, cwd: Path | None = None, timeout: int = 180) -> tuple[int, str]:
    """Run a command, return (returncode, combined output). Never raises -
    a crashed/timed-out subprocess is recorded in the report, not fatal
    to the verification run."""
    log(f"$ {' '.join(str(c) for c in cmd)}")
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
        )
        output = proc.stdout + proc.stderr
        log(output)
        log(f"[exit code: {proc.returncode}]")
        return proc.returncode, output
    except subprocess.TimeoutExpired as e:
        msg = f"[TIMED OUT after {timeout}s]"
        log(msg)
        return -1, msg
    except Exception as e:
        msg = f"[FAILED TO RUN: {e}]"
        log(msg)
        return -1, msg


def main() -> int:
    overall_problems: list[str] = []

    log("MOVIE CLIP FINDER - VERIFICATION REPORT")
    log(f"Generated: {datetime.now().isoformat()}")
    log(f"Project root: {PROJECT_ROOT}")

    # ------------------------------------------------------------------
    section("[1] ENVIRONMENT")
    # ------------------------------------------------------------------
    log(f"Python: {sys.version}")
    rc, _ = run(["python", "--version"])
    rc_ff, out_ff = run(["ffmpeg", "-version"])
    rc_fp, out_fp = run(["ffprobe", "-version"])
    if rc_ff != 0:
        overall_problems.append("ffmpeg not found or not working - required for extraction")
    if rc_fp != 0:
        overall_problems.append("ffprobe not found or not working - required for probing/verification")

    has_gemini_key = bool(os.environ.get("GEMINI_API_KEY"))
    has_groq_key = bool(os.environ.get("GROQ_API_KEY"))
    log(f"GEMINI_API_KEY set: {has_gemini_key}")
    log(f"GROQ_API_KEY set: {has_groq_key}")

    # ------------------------------------------------------------------
    section("[2] TEST SUITE (pytest tests/ -v)")
    # ------------------------------------------------------------------
    pytest_rc, pytest_output = run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        cwd=PROJECT_ROOT, timeout=600,
    )
    if pytest_rc != 0:
        overall_problems.append(f"pytest exited with code {pytest_rc} - see section [2] for details")

    # ------------------------------------------------------------------
    section("[3] SYNTHETIC END-TO-END PROJECT TEST (no real movie needed)")
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="clipfinder_verify_") as tmp:
        tmp_path = Path(tmp)
        projects_dir = tmp_path / "projects"
        video_a = tmp_path / "source_a.mp4"
        video_b = tmp_path / "source_b.mp4"
        srt_a = tmp_path / "source_a.srt"
        srt_b = tmp_path / "source_b.srt"
        narration_file = tmp_path / "narration.txt"

        log(f"Working directory: {tmp_path}")

        # --- build synthetic sources ---
        log("\n--- Building synthetic test video A (red->blue hard cut at 5s, mp3 audio) ---")
        run([
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=red:size=320x240:duration=5:rate=25",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=5",
            "-c:v", "libx264", "-c:a", "libmp3lame", "-b:a", "128k",
            "-shortest", "-loglevel", "error", str(video_a),
        ])
        srt_a.write_text(
            "1\n00:00:01,000 --> 00:00:03,000\nMara approaches the lighthouse.\n\n"
            "2\n00:00:03,500 --> 00:00:04,800\nBram is trapped under the mast.\n",
            encoding="utf-8",
        )

        log("\n--- Building synthetic test video B ---")
        run([
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=green:size=320x240:duration=5:rate=25",
            "-f", "lavfi", "-i", "sine=frequency=220:duration=5",
            "-c:v", "libx264", "-c:a", "libmp3lame", "-b:a", "128k",
            "-shortest", "-loglevel", "error", str(video_b),
        ])
        srt_b.write_text(
            "1\n00:00:01,000 --> 00:00:03,000\nAn unrelated scene plays here.\n",
            encoding="utf-8",
        )

        narration_file.write_text(
            "Mara approaches the lighthouse. Bram is trapped under the mast.\n",
            encoding="utf-8",
        )

        # --- CLI walkthrough ---
        log("\n--- [3.1] project create ---")
        run([sys.executable, "main.py", "project", "create", "verify_proj",
             "--projects-dir", str(projects_dir)], cwd=PROJECT_ROOT)

        log("\n--- [3.2] source add (source_001) ---")
        run([sys.executable, "main.py", "source", "add",
             "--project", "verify_proj", "--projects-dir", str(projects_dir),
             "--video", str(video_a), "--subtitles", str(srt_a), "--name", "Source A"],
            cwd=PROJECT_ROOT)

        log("\n--- [3.3] source add (source_002) ---")
        run([sys.executable, "main.py", "source", "add",
             "--project", "verify_proj", "--projects-dir", str(projects_dir),
             "--video", str(video_b), "--subtitles", str(srt_b), "--name", "Source B"],
            cwd=PROJECT_ROOT)

        log("\n--- [3.4] source list ---")
        run([sys.executable, "main.py", "source", "list",
             "--project", "verify_proj", "--projects-dir", str(projects_dir)], cwd=PROJECT_ROOT)

        log("\n--- [3.5] narration set ---")
        run([sys.executable, "main.py", "narration", "set",
             "--project", "verify_proj", "--projects-dir", str(projects_dir), str(narration_file)],
            cwd=PROJECT_ROOT)

        log("\n--- [3.6] Injecting synthetic sync candidates directly (offline-safe extract test) ---")
        try:
            sys.path.insert(0, str(PROJECT_ROOT))
            from app.database import db as db_mod
            from app.project.manager import get_project_paths

            paths = get_project_paths(projects_dir, "verify_proj")
            with db_mod.open_db(paths.db_path) as conn:
                beats = db_mod.replace_narration_beats(conn, [
                    "Mara approaches the lighthouse.",
                    "Bram is trapped under the mast.",
                ])

                class FakeCandidate:
                    def __init__(self, start, end, confidence, reason, status):
                        self.start, self.end = start, end
                        self.confidence, self.reason, self.status = confidence, reason, status

                db_mod.add_search_candidates(
                    conn, beat_id=beats[0].id, source_id="source_001",
                    candidates=[FakeCandidate(1.0, 3.0, 0.9, "verification test", "matched")],
                    provider="verification-script", model="synthetic",
                )
                db_mod.add_search_candidates(
                    conn, beat_id=beats[1].id, source_id="source_001",
                    candidates=[FakeCandidate(3.5, 4.8, 0.85, "verification test", "matched")],
                    provider="verification-script", model="synthetic",
                )
            log("Injected 2 synthetic matched candidates directly into project.db (bypassing AI call).")
        except Exception:
            log("ERROR injecting synthetic candidates:")
            log(traceback.format_exc())
            overall_problems.append("Failed to inject synthetic test candidates - see section [3.6]")

        log("\n--- [3.7] check-match ---")
        run([sys.executable, "main.py", "check-match",
             "--project", "verify_proj", "--projects-dir", str(projects_dir)], cwd=PROJECT_ROOT)

        log("\n--- [3.8] status ---")
        run([sys.executable, "main.py", "status",
             "--project", "verify_proj", "--projects-dir", str(projects_dir)], cwd=PROJECT_ROOT)

        log("\n--- [3.9] inspect --beat 1 ---")
        run([sys.executable, "main.py", "inspect",
             "--project", "verify_proj", "--projects-dir", str(projects_dir), "--beat", "1"],
            cwd=PROJECT_ROOT)

        log("\n--- [3.10] extract ---")
        extract_rc, extract_out = run([sys.executable, "main.py", "extract",
             "--project", "verify_proj", "--projects-dir", str(projects_dir)], cwd=PROJECT_ROOT)
        if extract_rc != 0:
            overall_problems.append("`extract` command exited non-zero - see section [3.10]")

        log("\n--- [3.11] Verifying output files ---")
        paths = get_project_paths(projects_dir, "verify_proj")
        clips = sorted(paths.clips_dir.rglob("*.mp4")) if paths.clips_dir.exists() else []
        clips_all = sorted(paths.clips_all_dir.glob("*.mp4")) if paths.clips_all_dir.exists() else []
        log(f"clips/ files: {[str(p.relative_to(paths.clips_dir)) for p in clips]}")
        log(f"clips_all/ files: {[p.name for p in clips_all]}")

        if len(clips) != 2:
            overall_problems.append(f"Expected 2 exported clips, found {len(clips)}")
        if len(clips_all) != 2:
            overall_problems.append(f"Expected 2 clips in clips_all/, found {len(clips_all)}")

        if paths.manifest_path.exists():
            log(f"\nmanifest.json contents:\n{paths.manifest_path.read_text()}")
        else:
            overall_problems.append("manifest.json was not created")

        log("\n--- Audio codec preservation check (the Stage-1 fix) ---")
        for clip in clips:
            rc, out = run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                            "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(clip)])
            codec = out.strip()
            log(f"{clip.name}: audio codec = {codec!r} (source was mp3; must still be mp3, NOT aac)")
            if codec != "mp3":
                overall_problems.append(
                    f"AUDIO RE-ENCODING REGRESSION: {clip.name} has audio codec {codec!r}, expected 'mp3' "
                    f"(accurate mode must copy audio, not re-encode it)"
                )

        # ------------------------------------------------------------------
        section("[4] REAL AI SYNC TEST (optional - uses your API key if set)")
        # ------------------------------------------------------------------
        if has_gemini_key:
            log("GEMINI_API_KEY found - running a real `sync` call against source_001 only, beat 1 only.")
            run([sys.executable, "main.py", "sync",
                 "--project", "verify_proj", "--projects-dir", str(projects_dir),
                 "--preset", "gemini", "--beat", "1"], cwd=PROJECT_ROOT, timeout=60)
        elif has_groq_key:
            log("GROQ_API_KEY found, but Groq has no embedding model needed here - "
                "note Groq IS usable for beat/sync chat calls, attempting a real `sync` call.")
            run([sys.executable, "main.py", "sync",
                 "--project", "verify_proj", "--projects-dir", str(projects_dir),
                 "--preset", "groq", "--beat", "1"], cwd=PROJECT_ROOT, timeout=60)
        else:
            log("SKIPPED: no GEMINI_API_KEY or GROQ_API_KEY found in environment. "
                "Set one and re-run this script to also verify real AI connectivity. "
                "This is not a failure - everything else in this report is independent of it.")

    # ------------------------------------------------------------------
    section("[5] SUMMARY")
    # ------------------------------------------------------------------
    if overall_problems:
        log(f"{len(overall_problems)} PROBLEM(S) FOUND:")
        for p in overall_problems:
            log(f"  - {p}")
    else:
        log("No problems detected.")

    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n\nFull report written to: {REPORT_PATH.resolve()}")

    return 1 if overall_problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

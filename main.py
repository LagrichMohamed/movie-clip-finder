"""
CLI for the multi-source movie clip finder (docs/ARCHITECTURE.md).

Project-scoped commands (--project NAME) manage a project under
--projects-dir (default: projects/):
    project create, source add, source list, narration set, sync,
    check-match, inspect, extract, config, status, sync-offset

Generic utilities (no project needed):
    extract-raw, search-srt

Run with no arguments for an interactive menu.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.ai.openai_compatible import OpenAICompatibleProvider
from app.ai.presets import PresetError, resolve_provider_settings
from app.ai.provider import AIProviderError
from app.core.timestamps import TimeRange, srt_timestamp_to_seconds, apply_padding
from app.database import db
from app.extraction.ffmpeg_extractor import extract_clip, ExtractionError, FFmpegNotFoundError
from app.media.probe import probe_movie, ProbeError, FFprobeNotFoundError
from app.pipeline.export import CandidateToExport, export_candidates_to_clips, flatten_clips_into_collection_folder
from app.project.manager import (
    create_project, get_project_paths, add_source, list_sources as list_project_sources,
    read_source, set_narration, read_narration, read_project_config, write_project_config,
    find_single_file, ProjectFileError, TEXT_EXTENSIONS,
)
from app.subtitles.srt_parser import parse_subtitle_file, search_entries
from app.subtitles.sync import SyncAnchor, duration_sanity_check, offset_from_anchors
from app.sync.engine import sync_beats_against_sources

DEFAULT_PROJECTS_DIR = "projects"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _resolve_project_paths(args: argparse.Namespace):
    """Resolve --project into ProjectPaths. If --project is omitted and
    exactly one project exists under --projects-dir, infer it (matches
    the documented CLI examples, which don't pass --project on every
    call) - but require an explicit --project whenever there's any
    ambiguity, never guess between multiple projects."""
    projects_dir = Path(getattr(args, "projects_dir", DEFAULT_PROJECTS_DIR))
    project_name = getattr(args, "project", None)

    if project_name:
        return get_project_paths(projects_dir, project_name)

    if not projects_dir.exists():
        print(f"ERROR: no --project given and {projects_dir} does not exist yet. "
              f"Run `project create NAME` first.", file=sys.stderr)
        return None

    candidates = sorted(d.name for d in projects_dir.iterdir() if d.is_dir() and (d / "project.yaml").exists())
    if not candidates:
        print(f"ERROR: no --project given and no projects found under {projects_dir}.", file=sys.stderr)
        return None
    if len(candidates) > 1:
        print(f"ERROR: no --project given and multiple projects exist ({', '.join(candidates)}) - "
              f"pass --project NAME to pick one.", file=sys.stderr)
        return None

    return get_project_paths(projects_dir, candidates[0])


def _build_provider(args: argparse.Namespace, paths, *, model_kind: str = "chat"):
    """Resolve provider settings: explicit CLI flags > CLI --preset >
    project.yaml's saved provider config > error. Returns
    (provider, provider_label, model_label) or raises PresetError."""
    preset_name = getattr(args, "preset", None)
    base_url = getattr(args, "base_url", None)
    model = getattr(args, "model", None)
    api_key_env = getattr(args, "api_key_env", None)

    if not preset_name and not base_url and not model:
        try:
            config = read_project_config(paths)
            provider_cfg = config.get("provider", {})
            preset_name = provider_cfg.get("preset")
            api_key_env = api_key_env or provider_cfg.get("api_key_env")
        except ProjectFileError:
            pass

    resolved_base_url, resolved_model, resolved_api_key_env = resolve_provider_settings(
        preset_name=preset_name, base_url=base_url, model=model,
        api_key_env=api_key_env, model_kind=model_kind,
    )
    provider = OpenAICompatibleProvider(
        base_url=resolved_base_url, model=resolved_model, api_key_env=resolved_api_key_env,
    )
    provider_label = preset_name or resolved_base_url
    return provider, provider_label, resolved_model


def _parse_time(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return srt_timestamp_to_seconds(value)


# ---------------------------------------------------------------------------
# project create
# ---------------------------------------------------------------------------

def cmd_project_create(args: argparse.Namespace) -> int:
    paths = create_project(args.projects_dir, args.name)
    print(f"Project ready at: {paths.root}")
    print("  narration/  - put narration.txt here (or use `narration set`)")
    print("  sources/    - registered via `source add`")
    print("  analysis/   - generated: project.db")
    print("  clips/      - generated: exported clips")
    print("  clips_all/  - generated: flat copy of every exported clip")
    print(f"\nNext: python main.py source add --project {args.name} --video ... --subtitles ... --name ...")
    return 0


# ---------------------------------------------------------------------------
# source add / list
# ---------------------------------------------------------------------------

def cmd_source_add(args: argparse.Namespace) -> int:
    paths = _resolve_project_paths(args)
    if paths is None:
        return 1

    try:
        source = add_source(
            paths, name=args.name, video_path=args.video, subtitles_path=args.subtitles,
            subtitles_language=args.subtitles_language,
            transcript_path=args.transcript, transcript_language=args.transcript_language,
        )
    except ProjectFileError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(f"Registered {source.source_id}: {source.name}")
    print(f"  video: {source.video_path}")
    print(f"  subtitles: {source.subtitles_path} ({source.subtitles_language})")
    if source.transcript_path:
        print(f"  transcript: {source.transcript_path} ({source.transcript_language})")

    # Probe + index immediately so `sync` never has to do first-time setup silently.
    try:
        meta = probe_movie(source.video_path)
    except (ProbeError, FFprobeNotFoundError) as e:
        print(f"WARNING: could not probe video ({e}); duration-based clamping/chronology fallback won't work until this is fixed.", file=sys.stderr)
        meta = None

    try:
        entries = parse_subtitle_file(source.subtitles_path)
    except Exception as e:
        print(f"ERROR: could not parse subtitles: {e}", file=sys.stderr)
        return 1

    with db.open_db(paths.db_path) as conn:
        db.upsert_source(
            conn, source_id=source.source_id, name=source.name, video_path=source.video_path,
            subtitles_path=source.subtitles_path, subtitles_language=source.subtitles_language,
            transcript_path=source.transcript_path, transcript_language=source.transcript_language,
            duration=meta.duration if meta else None, fps=meta.fps if meta else None,
            width=meta.width if meta else None, height=meta.height if meta else None,
        )
        count = db.add_subtitle_entries(conn, source_id=source.source_id, entries=entries)
        print(f"  indexed {count} subtitle entries")

        if source.transcript_path:
            transcript_text = Path(source.transcript_path).read_text(encoding="utf-8", errors="replace")
            db.set_transcript_document(conn, source_id=source.source_id, text=transcript_text)
            print(f"  loaded transcript ({len(transcript_text)} chars)")

    return 0


def cmd_source_list(args: argparse.Namespace) -> int:
    paths = _resolve_project_paths(args)
    if paths is None:
        return 1

    sources = list_project_sources(paths)
    if not sources:
        print("No sources registered yet. Run `source add` first.")
        return 0

    for s in sources:
        print(f"{s.source_id}: {s.name}")
        print(f"  video: {s.video_path}")
        print(f"  subtitles: {s.subtitles_path} ({s.subtitles_language})")
        if s.transcript_path:
            print(f"  transcript: {s.transcript_path}")
    return 0


# ---------------------------------------------------------------------------
# narration set
# ---------------------------------------------------------------------------

def cmd_narration_set(args: argparse.Namespace) -> int:
    paths = _resolve_project_paths(args)
    if paths is None:
        return 1

    script_path = args.file
    if script_path is None:
        try:
            script_path = str(find_single_file(paths.narration_dir, TEXT_EXTENSIONS, "narration"))
        except ProjectFileError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1

    text = Path(script_path).read_text(encoding="utf-8")
    set_narration(paths, text)
    print(f"Narration set from {script_path} ({len(text)} chars).")
    print("Run `sync` to generate beats and synchronize them against registered sources.")
    return 0


# ---------------------------------------------------------------------------
# sync
# ---------------------------------------------------------------------------

def cmd_sync(args: argparse.Namespace) -> int:
    paths = _resolve_project_paths(args)
    if paths is None:
        return 1

    try:
        narration_text = read_narration(paths)
    except ProjectFileError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    try:
        provider, provider_label, model_label = _build_provider(args, paths, model_kind="chat")
    except PresetError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    try:
        config = read_project_config(paths)
    except ProjectFileError:
        config = {}
    context_cfg = config.get("context", {})
    window_seconds = args.window_seconds if args.window_seconds is not None else context_cfg.get("window_seconds", 12.0)
    overlap_seconds = args.overlap_seconds if args.overlap_seconds is not None else context_cfg.get("overlap_seconds", 6.0)

    sync_cfg = config.get("sync", {})
    candidates_per_beat = args.candidates_per_beat if args.candidates_per_beat is not None else sync_cfg.get("candidates_per_beat", 3)
    min_clip_seconds = sync_cfg.get("min_clip_seconds", 1.5)
    if not isinstance(candidates_per_beat, int) or isinstance(candidates_per_beat, bool) or candidates_per_beat < 1:
        print(f"ERROR: candidates_per_beat must be a whole number >= 1, got {candidates_per_beat!r}", file=sys.stderr)
        return 1

    with db.open_db(paths.db_path) as conn:
        sources = db.list_sources(conn)
        if not sources:
            print("ERROR: no sources registered. Run `source add` first.", file=sys.stderr)
            return 1

        if args.regenerate_beats or not db.has_narration_beats(conn):
            print(f"Generating beats from narration via {provider_label} ({model_label})...")
            try:
                beat_strings = provider.create_beats(narration_text)
            except AIProviderError as e:
                print(f"ERROR: beat generation failed: {e}", file=sys.stderr)
                return 1
            db.replace_narration_beats(conn, beat_strings)
            print(f"Generated {len(beat_strings)} beat(s). Prior sync results for this project were cleared "
                  f"(regenerating beats invalidates old beat-id-keyed candidates).")

        beats_to_sync = db.get_narration_beats(conn) if args.beat is None else None
        beat_id = None
        if args.beat is not None:
            all_beats = db.get_narration_beats(conn)
            if not (1 <= args.beat <= len(all_beats)):
                print(f"ERROR: --beat must be between 1 and {len(all_beats)}", file=sys.stderr)
                return 1
            beat_id = all_beats[args.beat - 1].id

        print(f"Synchronizing against {len(sources)} source(s), mode={args.mode}, "
              f"up to {candidates_per_beat} candidate(s) per beat per source...")
        outcomes = sync_beats_against_sources(
            conn, provider, provider_label=provider_label, model_label=model_label,
            mode=args.mode, beat_id=beat_id,
            window_seconds=window_seconds, overlap_seconds=overlap_seconds,
            candidates_per_beat=candidates_per_beat, min_clip_seconds=min_clip_seconds,
        )

        for o in outcomes:
            marker = {"matched": "OK", "partial": "~~", "low_confidence": "? ",
                      "unmatched": "--", "error": "!!"}.get(o.status, "??")
            extra = f" ({o.error})" if o.error else ""
            print(f"  [{marker}] beat {o.beat_id} / {o.source_id}: {o.status} "
                  f"({o.candidate_count} candidate(s)){extra}")

        counts = {}
        for o in outcomes:
            counts[o.status] = counts.get(o.status, 0) + 1
        print(f"\nDone: {counts}")

    return 0


# ---------------------------------------------------------------------------
# check-match / status
# ---------------------------------------------------------------------------

def cmd_check_match(args: argparse.Namespace) -> int:
    paths = _resolve_project_paths(args)
    if paths is None:
        return 1

    with db.open_db(paths.db_path) as conn:
        beats = db.get_narration_beats(conn)
        if not beats:
            print("No narration beats yet. Run `narration set` then `sync`.")
            return 0

        summary = db.get_beat_status_summary(conn)
        counts = {}
        for beat in beats:
            status = summary.get(beat.id, "unmatched")
            counts[status] = counts.get(status, 0) + 1
            marker = {"matched": "OK", "partial": "~~", "low_confidence": "? ",
                      "unmatched": "--", "error": "!!"}.get(status, "??")
            print(f"[{marker}] beat {beat.beat_index}: {status:15s} {beat.narration[:70]}")

        print()
        print("Summary:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    paths = _resolve_project_paths(args)
    if paths is None:
        return 1

    print(f"Project: {paths.root}")
    with db.open_db(paths.db_path) as conn:
        sources = db.list_sources(conn)
        beats = db.get_narration_beats(conn)
        print(f"Sources registered: {len(sources)}")
        for s in sources:
            print(f"  {s.id}: {s.name}" + (f" (duration {s.duration:.0f}s)" if s.duration else ""))
        print(f"Narration beats: {len(beats)}")

        if beats:
            summary = db.get_beat_status_summary(conn)
            counts = {}
            for beat in beats:
                status = summary.get(beat.id, "unmatched")
                counts[status] = counts.get(status, 0) + 1
            print("Beat status:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    clips_exported = len(list(paths.clips_dir.rglob("*.mp4"))) if paths.clips_dir.exists() else 0
    print(f"Clips exported: {clips_exported}")
    return 0


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------

def cmd_inspect(args: argparse.Namespace) -> int:
    paths = _resolve_project_paths(args)
    if paths is None:
        return 1

    with db.open_db(paths.db_path) as conn:
        all_beats = db.get_narration_beats(conn)
        if not (1 <= args.beat <= len(all_beats)):
            print(f"ERROR: --beat must be between 1 and {len(all_beats)}", file=sys.stderr)
            return 1
        beat = all_beats[args.beat - 1]

        print(f"Beat {beat.beat_index}: {beat.narration}")
        print()

        candidates = db.get_search_candidates_for_beat(conn, beat.id)
        if not candidates:
            print("No candidates from any source.")
        for c in candidates:
            print(f"  [{c.source_id}] {c.start:.2f} -> {c.end:.2f}  "
                  f"confidence={c.confidence}  status={c.status}")
            print(f"      reason: {c.reason}")

        print()
        print("Sync run history:")
        for run in db.get_sync_runs_for_beat(conn, beat.id):
            err = f" error={run['error_message']}" if run["error_message"] else ""
            print(f"  [{run['started_at']}] {run['source_id']}: {run['status']} "
                  f"({run['candidate_count']} candidates) via {run['provider']}/{run['model']}{err}")
    return 0


# ---------------------------------------------------------------------------
# extract (project-scoped batch export)
# ---------------------------------------------------------------------------

def cmd_project_extract(args: argparse.Namespace) -> int:
    paths = _resolve_project_paths(args)
    if paths is None:
        return 1

    try:
        config = read_project_config(paths)
    except ProjectFileError:
        config = {}
    extraction_cfg = config.get("extraction", {})
    padding_before = args.padding_before if args.padding_before is not None else extraction_cfg.get("padding_before", 1.0)
    padding_after = args.padding_after if args.padding_after is not None else extraction_cfg.get("padding_after", 1.0)
    mode = args.mode or extraction_cfg.get("mode", "accurate")

    with db.open_db(paths.db_path) as conn:
        all_beats = db.get_narration_beats(conn)
        if not all_beats:
            print("ERROR: no narration beats. Run `narration set` then `sync` first.", file=sys.stderr)
            return 1

        if args.top is not None and args.top < 1:
            print("ERROR: --top must be at least 1", file=sys.stderr)
            return 1

        beats = all_beats
        if args.beat is not None:
            if not (1 <= args.beat <= len(all_beats)):
                print(f"ERROR: --beat must be between 1 and {len(all_beats)}", file=sys.stderr)
                return 1
            beats = [all_beats[args.beat - 1]]

        to_export = []
        for beat in beats:
            # Already sorted best-confidence-first across ALL sources.
            candidates = [
                c for c in db.get_search_candidates_for_beat(conn, beat.id)
                if c.status not in ("unmatched", "error")
            ]
            if args.top is not None:
                candidates = candidates[:args.top]
            per_source_index = {}
            for c in candidates:
                source = db.get_source(conn, c.source_id)
                if source is None:
                    continue
                per_source_index[c.source_id] = per_source_index.get(c.source_id, 0) + 1
                # Candidates are stored in subtitle time; an applied sync-offset
                # (`sync-offset --apply`) shifts them onto the video's timeline.
                offset = source.subtitle_offset or 0.0
                start = max(0.0, c.start + offset)
                end = max(start, c.end + offset)
                to_export.append(CandidateToExport(
                    beat_id=beat.beat_index, narration=beat.narration, source_id=c.source_id,
                    video_path=source.video_path, source_duration=source.duration,
                    candidate_index=per_source_index[c.source_id],
                    relevant_start=start, relevant_end=end, confidence=c.confidence,
                ))

        if not to_export:
            print("No exportable candidates found (run `sync` first, or check `check-match` for status).")
            return 0

        print(f"Exporting {len(to_export)} clip(s)...")
        result = export_candidates_to_clips(
            to_export, clips_dir=paths.clips_dir, padding_before=padding_before,
            padding_after=padding_after, mode=mode,
            max_candidate_duration=args.max_candidate_duration,
            allow_audio_reencode=args.allow_audio_reencode,
        )

        for w in result.warnings:
            print(f"WARNING [{w.clip_id}]: {w.message}")
        for e in result.errors:
            print(f"ERROR [{e.clip_id}]: {e.message}", file=sys.stderr)

        print(f"\nExported {len(result.output_paths)} clip(s) to {paths.clips_dir}")
        if result.errors:
            print(f"{len(result.errors)} clip(s) failed.", file=sys.stderr)

        copied = flatten_clips_into_collection_folder(paths.clips_dir, paths.clips_all_dir)
        print(f"Copied {copied} clip(s) into {paths.clips_all_dir} for easy grabbing.")

        result.write_manifest(paths.manifest_path)
        print(f"Wrote manifest: {paths.manifest_path}")

    return 1 if result.errors and not result.output_paths else 0


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def cmd_config(args: argparse.Namespace) -> int:
    paths = _resolve_project_paths(args)
    if paths is None:
        return 1

    try:
        config = read_project_config(paths)
    except ProjectFileError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    changed = False
    if args.provider_preset is not None:
        config.setdefault("provider", {})["preset"] = args.provider_preset
        changed = True
    if args.api_key_env is not None:
        config.setdefault("provider", {})["api_key_env"] = args.api_key_env
        changed = True
    if args.padding_before is not None:
        config.setdefault("extraction", {})["padding_before"] = args.padding_before
        changed = True
    if args.padding_after is not None:
        config.setdefault("extraction", {})["padding_after"] = args.padding_after
        changed = True
    if args.mode is not None:
        config.setdefault("extraction", {})["mode"] = args.mode
        changed = True
    if args.candidates_per_beat is not None:
        if args.candidates_per_beat < 1:
            print("ERROR: --candidates-per-beat must be at least 1", file=sys.stderr)
            return 1
        config.setdefault("sync", {})["candidates_per_beat"] = args.candidates_per_beat
        changed = True
    if args.min_clip_seconds is not None:
        if args.min_clip_seconds <= 0:
            print("ERROR: --min-clip-seconds must be greater than 0", file=sys.stderr)
            return 1
        config.setdefault("sync", {})["min_clip_seconds"] = args.min_clip_seconds
        changed = True
    if args.window_seconds is not None:
        config.setdefault("context", {})["window_seconds"] = args.window_seconds
        changed = True
    if args.overlap_seconds is not None:
        config.setdefault("context", {})["overlap_seconds"] = args.overlap_seconds
        changed = True

    if changed:
        write_project_config(paths, config)
        print("Updated project.yaml.")

    print(json.dumps(config, indent=2))
    print("\n(API keys are never stored here - only the environment variable NAME to read them from.)")
    return 0


# ---------------------------------------------------------------------------
# sync-offset (subtitle sync correction, per source)
# ---------------------------------------------------------------------------

def cmd_sync_offset(args: argparse.Namespace) -> int:
    paths = _resolve_project_paths(args)
    if paths is None:
        return 1

    with db.open_db(paths.db_path) as conn:
        source = db.get_source(conn, args.source)
        if source is None:
            print(f"ERROR: no such source: {args.source}", file=sys.stderr)
            return 1

        print(f"Source {source.source_id}: current offset={source.subtitle_offset} "
              f"confidence={source.offset_confidence}")

        if source.duration is not None:
            last_end = db.get_subtitle_last_end_time(conn, source.id)
            if last_end is not None:
                result = duration_sanity_check(source.duration, last_end)
                print(f"\nDURATION CHECK confidence={result.confidence}: {result.notes}")

        sync_result = None
        if args.anchor:
            anchors = []
            for raw in args.anchor:
                try:
                    sub_ts, actual_ts = raw.split(",")
                    anchors.append(SyncAnchor(subtitle_timestamp=float(sub_ts), actual_timestamp=float(actual_ts)))
                except ValueError:
                    print(f"ERROR: --anchor must be 'SUBTITLE_SECONDS,ACTUAL_SECONDS', got {raw!r}", file=sys.stderr)
                    return 1
            sync_result = offset_from_anchors(anchors)
            print(f"\nANCHOR-BASED OFFSET offset={sync_result.offset:+.3f}s "
                  f"confidence={sync_result.confidence}: {sync_result.notes}")

        if sync_result is None:
            print("\nNo --anchor given - nothing to apply.")
            return 0

        if not args.apply:
            print(f"\nDry run - NOT applied. Re-run with --apply to store offset={sync_result.offset:+.3f}s.")
            return 0

        db.set_subtitle_offset(conn, source_id=source.id, offset=sync_result.offset, confidence=sync_result.confidence)
        print(f"\nApplied offset={sync_result.offset:+.3f}s to {source.id}.")
    return 0


# ---------------------------------------------------------------------------
# Generic utilities (not project-scoped)
# ---------------------------------------------------------------------------

def cmd_extract_raw(args: argparse.Namespace) -> int:
    """Manual single-clip extraction by explicit path, independent of any
    project - useful for ad-hoc testing/debugging."""
    relevant = TimeRange(start=_parse_time(args.start), end=_parse_time(args.end))
    export_range = apply_padding(relevant, args.padding_before, args.padding_after, movie_duration=None)

    print(f"Relevant: {relevant.start:.3f} -> {relevant.end:.3f}")
    print(f"Export (padded): {export_range.start:.3f} -> {export_range.end:.3f}")

    try:
        result = extract_clip(
            args.source, args.output, export_range, mode=args.mode,
            allow_audio_reencode=args.allow_audio_reencode,
        )
    except FFmpegNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except ExtractionError as e:
        print(f"ERROR: {e}\nffmpeg stderr:\n{e.stderr}", file=sys.stderr)
        return 1

    print(f"Wrote: {result.output_path} (mode={result.mode})")
    return 0


def cmd_search_srt(args: argparse.Namespace) -> int:
    entries = parse_subtitle_file(args.srt)
    print(f"Loaded {len(entries)} subtitle entries from {args.srt}")
    matches = search_entries(entries, args.keywords)
    print(f"{len(matches)} match(es) for {args.keywords}:\n")
    for m in matches:
        print(f"  [{m.sequence}] {m.start:.3f} -> {m.end:.3f}: {m.text!r}")
    return 0


# ---------------------------------------------------------------------------
# Interactive menu
# ---------------------------------------------------------------------------

def run_interactive_menu() -> int:
    menu = """
Movie Clip Finder
=================
 1. Create project
 2. Add source
 3. List sources
 4. Set narration
 5. Synchronize narration
 6. Check transcript/subtitle match
 7. Inspect matches
 8. Extract clips
 9. Configure API
10. Show project status
11. Exit
"""
    while True:
        print(menu)
        choice = input("Choose an option: ").strip()

        if choice in ("11", "exit", "quit", ""):
            return 0

        project = input("Project name: ").strip()
        ns = argparse.Namespace(project=project, projects_dir=DEFAULT_PROJECTS_DIR)

        if choice == "1":
            cmd_project_create(argparse.Namespace(name=project, projects_dir=DEFAULT_PROJECTS_DIR))
        elif choice == "2":
            ns.video = input("Video path: ").strip()
            ns.subtitles = input("Subtitles path: ").strip()
            ns.subtitles_language = input("Subtitles language [en]: ").strip() or "en"
            transcript = input("Transcript path (blank for none): ").strip()
            ns.transcript = transcript or None
            ns.transcript_language = "en"
            ns.name = input("Source display name: ").strip()
            cmd_source_add(ns)
        elif choice == "3":
            cmd_source_list(ns)
        elif choice == "4":
            ns.file = input("Narration text file path: ").strip() or None
            cmd_narration_set(ns)
        elif choice == "5":
            ns.mode = input("Mode [all/unmatched-only/low-confidence-only] (default all): ").strip() or "all"
            ns.beat = None
            ns.preset = input("Provider preset [gemini]: ").strip() or None
            ns.base_url = None
            ns.model = None
            ns.api_key_env = None
            ns.window_seconds = None
            ns.overlap_seconds = None
            ns.regenerate_beats = False
            ns.candidates_per_beat = None
            cmd_sync(ns)
        elif choice == "6":
            cmd_check_match(ns)
        elif choice == "7":
            try:
                ns.beat = int(input("Beat number: ").strip())
            except ValueError:
                print("Invalid beat number.")
                continue
            cmd_inspect(ns)
        elif choice == "8":
            ns.beat = None
            ns.top = None
            ns.padding_before = None
            ns.padding_after = None
            ns.mode = None
            ns.allow_audio_reencode = False
            ns.max_candidate_duration = 30.0
            cmd_project_extract(ns)
        elif choice == "9":
            ns.provider_preset = input("Provider preset (blank to skip): ").strip() or None
            ns.api_key_env = input("API key env var (blank to skip): ").strip() or None
            cpb = input("Candidates per beat (blank to skip): ").strip()
            ns.candidates_per_beat = int(cpb) if cpb.isdigit() else None
            ns.min_clip_seconds = None
            ns.padding_before = None
            ns.padding_after = None
            ns.mode = None
            ns.window_seconds = None
            ns.overlap_seconds = None
            cmd_config(ns)
        elif choice == "10":
            cmd_status(ns)
        else:
            print("Unrecognized option.")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _add_project_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--project", default=None, help="Project name (inferred if exactly one project exists)")
    parser.add_argument("--projects-dir", default=DEFAULT_PROJECTS_DIR, help=f"Where projects live (default: {DEFAULT_PROJECTS_DIR})")


def _add_provider_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preset", default=None, help="Provider shortcut: gemini (free, recommended), groq (free, chat only), ollama (local, optional)")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (overrides --preset)")
    parser.add_argument("--model", default=None, help="Model name (overrides --preset)")
    parser.add_argument("--api-key-env", default=None, help="Env var holding the API key (overrides --preset)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clipfinder")
    sub = parser.add_subparsers(dest="command")

    p_proj = sub.add_parser("project", help="Manage projects")
    proj_sub = p_proj.add_subparsers(dest="project_command", required=True)
    p_proj_create = proj_sub.add_parser("create", help="Create a project's folder skeleton")
    p_proj_create.add_argument("name")
    p_proj_create.add_argument("--projects-dir", default=DEFAULT_PROJECTS_DIR)
    p_proj_create.set_defaults(func=cmd_project_create)

    p_src = sub.add_parser("source", help="Manage sources")
    src_sub = p_src.add_subparsers(dest="source_command", required=True)

    p_src_add = src_sub.add_parser("add", help="Register a video source")
    _add_project_args(p_src_add)
    p_src_add.add_argument("--video", required=True)
    p_src_add.add_argument("--subtitles", required=True)
    p_src_add.add_argument("--subtitles-language", default="en")
    p_src_add.add_argument("--transcript", default=None)
    p_src_add.add_argument("--transcript-language", default="en")
    p_src_add.add_argument("--name", required=True)
    p_src_add.set_defaults(func=cmd_source_add)

    p_src_list = src_sub.add_parser("list", help="List registered sources")
    _add_project_args(p_src_list)
    p_src_list.set_defaults(func=cmd_source_list)

    p_narr = sub.add_parser("narration", help="Manage narration")
    narr_sub = p_narr.add_subparsers(dest="narration_command", required=True)
    p_narr_set = narr_sub.add_parser("set", help="Set the project's narration text")
    _add_project_args(p_narr_set)
    p_narr_set.add_argument("file", nargs="?", default=None, help="Path to narration text file (omit to auto-discover from narration/)")
    p_narr_set.set_defaults(func=cmd_narration_set)

    p_sync = sub.add_parser("sync", help="Generate beats (if needed) and synchronize them against all registered sources")
    _add_project_args(p_sync)
    _add_provider_args(p_sync)
    p_sync.add_argument("--mode", choices=["all", "unmatched-only", "low-confidence-only"], default="all")
    p_sync.add_argument("--beat", type=int, default=None, help="Sync only this beat number (1-based), ignoring --mode")
    p_sync.add_argument("--candidates-per-beat", type=int, default=None, help="Candidates to keep per beat per source (default: project setting, initially 3)")
    p_sync.add_argument("--window-seconds", type=float, default=None)
    p_sync.add_argument("--overlap-seconds", type=float, default=None)
    p_sync.add_argument("--regenerate-beats", action="store_true", help="Force re-generating beats from narration even if beats already exist (clears prior sync results)")
    p_sync.set_defaults(func=cmd_sync)

    p_check = sub.add_parser("check-match", help="Show per-beat synchronization status")
    _add_project_args(p_check)
    p_check.set_defaults(func=cmd_check_match)

    p_status = sub.add_parser("status", help="Show project-level status dashboard")
    _add_project_args(p_status)
    p_status.set_defaults(func=cmd_status)

    p_inspect = sub.add_parser("inspect", help="Show every candidate + sync history for one beat")
    _add_project_args(p_inspect)
    p_inspect.add_argument("--beat", type=int, required=True)
    p_inspect.set_defaults(func=cmd_inspect)

    p_extract = sub.add_parser("extract", help="Export clips for synchronized candidates")
    _add_project_args(p_extract)
    p_extract.add_argument("--beat", type=int, default=None, help="Export only this beat number")
    p_extract.add_argument("--top", type=int, default=None, help="Keep only the N highest-confidence candidates per beat (across all sources). Default: export every candidate.")
    p_extract.add_argument("--padding-before", type=float, default=None)
    p_extract.add_argument("--padding-after", type=float, default=None)
    p_extract.add_argument("--mode", choices=["fast", "accurate"], default=None)
    p_extract.add_argument("--allow-audio-reencode", action="store_true")
    p_extract.add_argument("--max-candidate-duration", type=float, default=30.0)
    p_extract.set_defaults(func=cmd_project_extract)

    p_config = sub.add_parser("config", help="Show or update project.yaml defaults")
    _add_project_args(p_config)
    p_config.add_argument("--provider-preset", default=None)
    p_config.add_argument("--api-key-env", default=None)
    p_config.add_argument("--padding-before", type=float, default=None)
    p_config.add_argument("--padding-after", type=float, default=None)
    p_config.add_argument("--mode", choices=["fast", "accurate"], default=None)
    p_config.add_argument("--candidates-per-beat", type=int, default=None, help="How many candidates to keep for each beat (per source)")
    p_config.add_argument("--min-clip-seconds", type=float, default=None, help="Shortest clip worth keeping when trimming overlapping footage")
    p_config.add_argument("--window-seconds", type=float, default=None)
    p_config.add_argument("--overlap-seconds", type=float, default=None)
    p_config.set_defaults(func=cmd_config)

    p_offset = sub.add_parser("sync-offset", help="Analyze/apply a subtitle sync offset for one source")
    _add_project_args(p_offset)
    p_offset.add_argument("--source", required=True, help="source_id, e.g. source_001")
    p_offset.add_argument("--anchor", action="append", metavar="SUB_TS,ACTUAL_TS")
    p_offset.add_argument("--apply", action="store_true")
    p_offset.set_defaults(func=cmd_sync_offset)

    p_extract_raw = sub.add_parser("extract-raw", help="Manually extract a single padded clip via FFmpeg (no project needed)")
    p_extract_raw.add_argument("source")
    p_extract_raw.add_argument("start")
    p_extract_raw.add_argument("end")
    p_extract_raw.add_argument("output")
    p_extract_raw.add_argument("--padding-before", type=float, default=1.0)
    p_extract_raw.add_argument("--padding-after", type=float, default=1.0)
    p_extract_raw.add_argument("--mode", choices=["fast", "accurate"], default="accurate")
    p_extract_raw.add_argument("--allow-audio-reencode", action="store_true")
    p_extract_raw.set_defaults(func=cmd_extract_raw)

    p_search = sub.add_parser("search-srt", help="Keyword-search a subtitle file (no project needed)")
    p_search.add_argument("srt")
    p_search.add_argument("keywords", nargs="+")
    p_search.set_defaults(func=cmd_search_srt)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not getattr(args, "command", None):
        return run_interactive_menu()

    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""ytp CLI — pull, analyze, match, and render YouTube Poops.

Usage examples:
    ytp ingest <url-or-playlist> [--force]
    ytp analyze [video_id ...] | --all
    ytp generate "text to speak" -o out.mp4 [--mode word|phone|hybrid]
    ytp auto <video_id> [--target 60]
    ytp render timeline.edl -o out.mp4
    ytp stats
    ytp find "long live the new flesh" [-n 10] [--source ID]
    ytp serve [--port 7777]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ytpgen.config import load_config, workspace_dir

logger = logging.getLogger("ytp")


def _db(cfg: dict):
    from ytpgen.index import Index

    return Index(workspace_dir(cfg) / "index.db")


def _open_config(args: argparse.Namespace) -> dict:
    cfg_path = getattr(args, "config", None) or "config/ytp.yaml"
    cfg = load_config(cfg_path if Path(cfg_path).exists() else None)
    if getattr(args, "workspace", None):
        cfg["workspace"] = args.workspace
    return cfg


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_ingest(args: argparse.Namespace) -> int:
    from ytpgen.acquire.ingest import Ingestor

    cfg = _open_config(args)
    db = _db(cfg)
    result = Ingestor(cfg, db.conn).ingest(args.targets, force=args.force)
    print(json.dumps(result, indent=2))
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from ytpgen.analyze.segment import Segmenter

    cfg = _open_config(args)
    db = _db(cfg)
    seg = Segmenter(cfg, db.conn)

    if args.all:
        done = set() if args.force else db.analyze_source_ids()  # don't re-transcribe a whole library
        video_ids = [r["video_id"] for r in db.all_sources() if r["id"] not in done]
    else:
        video_ids = args.video_ids

    if not video_ids:
        print("Nothing to analyze: pass video ids or --all", file=sys.stderr)
        return 1

    for vid in video_ids:
        row = db.conn.execute(
            "SELECT * FROM sources WHERE video_id = ?", (vid,)
        ).fetchone()
        if row is None:
            print(f"Unknown video id: {vid}", file=sys.stderr)
            continue
        result = seg.analyze(
            {
                "video_id": row["video_id"],
                "title": row["title"],
                "local_path": row["local_path"],
            },
            db,
        )
        print(f"{vid}: {result}")
    print(json.dumps(db.stats(), indent=2))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    from ytpgen.compose.matcher import Matcher
    from ytpgen.compose.edl import save_edl
    from ytpgen.compose.renderer import Renderer

    cfg = _open_config(args)
    db = _db(cfg)
    clips = Matcher(cfg).resolve_sentence(args.text, db, mode=args.mode)
    if not clips:
        print("No clips matched — run `ytp ingest` first.", file=sys.stderr)
        return 1

    edl = Matcher.edl_from_clips(
        clips, fps=cfg["compose"]["fps"],
        width=cfg["compose"]["width"], height=cfg["compose"]["height"],
    )
    edl_path = Path(args.output).with_suffix(".edl.json")
    save_edl(edl, edl_path)
    out = Renderer(cfg).render(edl, Path(args.output))
    print(f"edl:     {edl_path}")
    print(f"output:  {out}")
    return 0


def _source_ids(args: argparse.Namespace, cfg: dict, db) -> set[int] | None:
    """--films (video_id prefixes) and --clean (only sources listed in <workspace>/clean_sources.txt:
    public domain or otherwise licensed for commercial use; one video_id per line, # comments)."""
    rows = db.all_sources()
    keep = None
    if getattr(args, "films", None):
        keep = {r["id"] for r in rows if any(r["video_id"].startswith(f) for f in args.films)}
    if getattr(args, "clean", False):
        f = workspace_dir(cfg) / "clean_sources.txt"
        listed = {l.split("#")[0].strip() for l in f.read_text().splitlines()} - {""} if f.exists() else set()
        clean = {r["id"] for r in rows if r["video_id"] in listed}
        keep = clean if keep is None else keep & clean
    return keep


def cmd_recite(args: argparse.Namespace) -> int:
    from ytpgen.compose.edl import save_edl
    from ytpgen.compose.matcher import Matcher
    from ytpgen.compose.phrases import derive_phrases
    from ytpgen.compose.recite import cover
    from ytpgen.compose.renderer import Renderer
    from ytpgen.compose.verify import transcribe, wer

    cfg = _open_config(args)
    db = _db(cfg)
    source_ids = _source_ids(args, cfg, db)
    if source_ids is not None and not source_ids:
        print("No films match --films/--clean.", file=sys.stderr)
        return 1
    phrases, out, best = derive_phrases(db.conn, source_ids), Path(args.output), None
    for k in range(max(1, args.tries)):  # each seed picks other takes of the same words; keep the take heard best
        clips, report = cover(args.text, phrases, db, Matcher(cfg), args.seed + k, source_ids,
                              mode="word" if args.whole_words else "hybrid")
        if k == 0:
            for span, how in report:
                print(f"  {how:>9}  {span}")
        if not clips:
            print("Nothing in the library says any of it.", file=sys.stderr)
            return 1
        edl = Matcher.edl_from_clips(clips, fps=cfg["compose"]["fps"],
                                     width=cfg["compose"]["width"], height=cfg["compose"]["height"])
        for ev, c in zip(edl.events, clips):  # a beat of air only where the text pauses ("I. think." sounded robotic)
            ev.effects = ["hold"] if c.pause else [e for e in ev.effects if e != "hold"]
        take = out if args.tries <= 1 else out.with_name(f"{out.stem}.try{k}{out.suffix}")
        Renderer(cfg).render(edl, take)
        heard = transcribe(cfg, take).strip()
        said = " ".join(span for span, how in report if how != "missing")  # judge only words someone actually said
        err = wer(said, heard)
        if args.tries > 1:
            print(f"  seed {args.seed + k}: wer {err:.2f}  {heard}")
        if best is None or err < best[0]:
            best = (err, take, edl, heard)
        if err == 0:
            break
    err, take, edl, heard = best
    if take != out:
        take.replace(out)
        for k in range(args.tries):
            out.with_name(f"{out.stem}.try{k}{out.suffix}").unlink(missing_ok=True)
    save_edl(edl, out.with_suffix(".edl.json"))
    print(f"output: {out}\nheard:  {heard}")
    return 0


def cmd_auto(args: argparse.Namespace) -> int:
    from ytpgen.compose.auto import AutoPooper
    from ytpgen.compose.edl import save_edl
    from ytpgen.compose.renderer import Renderer

    cfg = _open_config(args)
    db = _db(cfg)
    edl = AutoPooper(cfg, db.conn).plan(args.video_id, target_s=args.target)
    if not edl.events:
        print("Plan produced no events — is the video analyzed?", file=sys.stderr)
        return 1
    edl_path = Path(args.output).with_suffix(".edl.json")
    save_edl(edl, edl_path)
    out = Renderer(cfg).render(edl, Path(args.output))
    print(f"events:  {len(edl.events)}")
    print(f"edl:     {edl_path}")
    print(f"output:  {out}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    """v0.2: LLM writes with the footage; judge, render and verify the best drafts."""
    from ytpgen.compose.piece import make_piece

    cfg = _open_config(args)
    db = _db(cfg)
    source_ids = _source_ids(args, cfg, db)  # --films ShyGuy DuckandC, --clean
    if source_ids is not None and not source_ids:
        print("No films match --films/--clean.", file=sys.stderr)
        return 1
    try:
        results = make_piece(cfg, db, Path(args.output), args.tone, args.theme, source_ids=source_ids,
                             seconds=args.seconds, drafts=args.drafts, render=args.render,
                             max_wer=args.max_wer, seed=args.seed, bridges=args.bridges, found_only=args.found_only, log=print)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    best = results[0]
    print(f"best: {best['file']}  ({best['title']!r}, wer={best['wer']})")
    print(f"  intended: {best['intended']}")
    print(f"  heard:    {best['heard']}")
    return 0


def cmd_tag(args: argparse.Namespace) -> int:
    """Describe who is on screen in every untagged scene (needs a vision LLM server)."""
    from ytpgen.analyze.tag import tag_scenes

    cfg = _open_config(args)
    n = tag_scenes(cfg, _db(cfg).conn)
    print(f"tagged {n} scene(s)")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    from ytpgen.compose.edl import load_edl
    from ytpgen.compose.renderer import Renderer

    cfg = _open_config(args)
    edl = load_edl(Path(args.edl))
    out = Renderer(cfg).render(edl, Path(args.output))
    print(f"output:  {out}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    cfg = _open_config(args)
    print(json.dumps(_db(cfg).stats(), indent=2))
    return 0


def cmd_find(args: argparse.Namespace) -> int:
    hits = _db(_open_config(args)).find_speech(" ".join(args.query), limit=args.n, sources=args.source or None)
    if args.json:
        print(json.dumps(hits, indent=1))
    for h in [] if args.json else hits:
        m = lambda t: "%d:%04.1f" % divmod(t, 60)
        print(f"{h['score']:.2f}  {h['source_id']:>4} {m(h['start_s'])}-{m(h['end_s'])}  {h['title'][:34]:34s}  {h['text']}")
    return 0 if hits else 1


def cmd_serve(args: argparse.Namespace) -> int:
    cfg = _open_config(args)
    from ytpgen.web.app import create_app

    app = create_app(cfg)
    app.run(host="127.0.0.1", port=args.port, debug=False)
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ytp", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workspace", help="Override workspace dir")
    p.add_argument("--config", help="Path to config yaml")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("ingest", help="Expand + download playlists/channels/videos")
    sp.add_argument("targets", nargs="+")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_ingest)

    sp = sub.add_parser("analyze", help="Scene-detect + transcribe + phone-index")
    sp.add_argument("video_ids", nargs="*")
    sp.add_argument("--all", action="store_true", help="every source not analyzed yet")
    sp.add_argument("--force", action="store_true", help="with --all: re-analyze everything")
    sp.set_defaults(func=cmd_analyze)

    sp = sub.add_parser("generate", help="Type a sentence; the library says it")
    sp.add_argument("text")
    sp.add_argument("-o", "--output", default="outputs/ytp_output.mp4")
    sp.add_argument("--mode", choices=["word", "phone", "hybrid"], default="hybrid")
    sp.set_defaults(func=cmd_generate)

    sp = sub.add_parser("recite", help="Say a fixed text (a quote): longest real runs of speech first")
    sp.add_argument("text")
    sp.add_argument("--films", nargs="+", help="only these films (video_id prefixes)")
    sp.add_argument("--clean", action="store_true", help="clean-cut tier: only <workspace>/clean_sources.txt sources")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--tries", type=int, default=1, help="re-roll up to N seeds until Whisper hears the text exactly")
    sp.add_argument("--whole-words", action="store_true",
                    help="only whole words people said: unsaid words are skipped (reported missing), never phone-spliced")
    sp.add_argument("-o", "--output", default="outputs/recite.mp4")
    sp.set_defaults(func=cmd_recite)

    sp = sub.add_parser("auto", help="Auto-generate a poop from one source")
    sp.add_argument("video_id")
    sp.add_argument("--target", type=int, default=60, help="Target duration seconds")
    sp.add_argument("-o", "--output", default="outputs/auto_poop.mp4")
    sp.set_defaults(func=cmd_auto)

    sp = sub.add_parser("plan", help="v0.2: compose a piece from whole phrases with an LLM")
    sp.add_argument("--tone", default="funny", help="funny | deep | free-text tone")
    sp.add_argument("--theme", help="optional theme; omit to let the footage decide")
    sp.add_argument("--seconds", type=int, default=30)
    sp.add_argument("--drafts", type=int, default=4)
    sp.add_argument("--render", type=int, default=2, help="render + verify the N cheapest drafts")
    sp.add_argument("--max-wer", type=float, default=0.35)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--films", nargs="+", help="only these films (video_id prefixes)")
    sp.add_argument("--clean", action="store_true", help="clean-cut tier: only <workspace>/clean_sources.txt sources")
    sp.add_argument("--found-only", action="store_true", help="no LLM-written glue words: only real lines")
    sp.add_argument("--bridges", type=int, default=0, help="generate up to N video bridges between cuts (ComfyUI + Wan 2.2)")
    sp.add_argument("-o", "--output", default="outputs/plan.mp4")
    sp.set_defaults(func=cmd_plan)

    sp = sub.add_parser("tag", help="Tag scenes with who/what is on screen (vision LLM)")
    sp.set_defaults(func=cmd_tag)

    sp = sub.add_parser("render", help="Render an existing EDL")
    sp.add_argument("edl")
    sp.add_argument("-o", "--output", default="outputs/render.mp4")
    sp.set_defaults(func=cmd_render)

    sub.add_parser("stats", help="Library statistics").set_defaults(func=cmd_stats)

    sp = sub.add_parser("find", help="Fuzzy speech search: who said something like this, and where")
    sp.add_argument("query", nargs="+")
    sp.add_argument("-n", type=int, default=10, help="hits to show")
    sp.add_argument("--source", type=int, action="append", help="only this source id (repeatable)")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_find)

    sp = sub.add_parser("serve", help="Local web UI")
    sp.add_argument("--port", type=int, default=7777)
    sp.set_defaults(func=cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

"""Command line: recognise, rate and sort a whole folder in one go.

Uses what the app learned from your corrections. Running it again re-sorts:
photos whose rating or kind changed are moved to their new folder.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from . import __version__
from .analyze import analyze_many, default_workers
from .classify import CATEGORIES, LABELS
from .loader import find_photos
from .names import PERSON, TYPE
from .organizer import FOLDERS, sync
from .scoring import Rater, composition, dark_ev
from .store import Store


def parse(argv):
    p = argparse.ArgumentParser(prog="raw-sorter", description="Recognise, rate and sort RAW photos "
                                "into <kind>/<1-5 stars | Unsharp> folders.")
    p.add_argument("input", type=Path, help="folder with RAW files (.CR3, .NEF, .ARW, .RAF, .DNG, ...)")
    p.add_argument("-o", "--output", type=Path, help="destination (default: <input>/Sorted)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--move", action="store_true", help="move instead of copy")
    g.add_argument("--xmp-only", action="store_true", help="only write ratings to XMP sidecars")
    p.add_argument("--no-xmp", action="store_true", help="do not write XMP sidecars")
    p.add_argument("--keep-names", action="store_true", help="keep the file names")
    p.add_argument("--name-pattern", metavar="P", default="",
                   help="rename to this pattern, e.g. '{date}_{time}_{nr}_{camera}' (2026-06-27_10-04-15_00_EOS 7D "
                        "Mark II.CR2); parts: {date} {time} {nr} {camera} {make} {original} {year} {month} {day} "
                        "{hour} {minute} {second}. Default: as set in the app"),
    p.add_argument("--no-categories", action="store_true", help="only star folders, no kind folders")
    p.add_argument("--only", nargs="+", choices=CATEGORIES, metavar="KIND", help=f"only these kinds: {', '.join(CATEGORIES)}")
    p.add_argument("--dry-run", action="store_true", help="only analyse and write report.csv")
    p.add_argument("-r", "--recursive", action="store_true", help="include sub-folders")
    p.add_argument("--include-jpeg", action="store_true", help="also JPEG/TIFF/PNG files")
    p.add_argument("--mode", choices=["auto", "relative", "absolute"])
    p.add_argument("--blur-threshold", type=float)
    p.add_argument("--relative-blur", type=float)
    p.add_argument("--fix-dark", action="store_true",
                   help="write the suggested exposure correction of dark photos into their XMP sidecars")
    p.add_argument("--ignore-learning", action="store_true", help="built-in rules only")
    p.add_argument("--watch", type=float, metavar="SECONDS",
                   help="hands-free: keep watching the folder and sort new photos every SECONDS (Ctrl+C stops)")
    p.add_argument("-j", "--workers", type=int, default=default_workers())
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    if not args.watch:
        return run(args)
    seen = None
    print(f"Hands-free: watching {args.input} (Ctrl+C stops)")
    try:
        while True:
            now = sorted(find_photos(args.input.expanduser().resolve(), args.recursive, args.include_jpeg,
                                     skip=(args.output or args.input / "Sorted").expanduser().resolve()))
            if now and now != seen:
                run(args)
                seen = now
            time.sleep(max(1.0, args.watch))
    except KeyboardInterrupt:
        return 0


def run(args) -> int:
    src = args.input.expanduser().resolve()
    if not src.is_dir():
        print(f"Not a folder: {src}", file=sys.stderr)
        return 2
    out = (args.output or src / "Sorted").expanduser().resolve()
    store = Store()
    s = store.load_settings()
    for name in ("mode", "blur_threshold", "relative_blur"):
        if getattr(args, name) is not None:
            setattr(s, name, getattr(args, name))
    taste, kinds = (None, None) if args.ignore_learning else store.load_models()

    photos = find_photos(src, args.recursive, args.include_jpeg, skip=out)
    if not photos:
        print("No RAW files found." + ("" if args.include_jpeg else " (--include-jpeg for JPEGs)"))
        return 1
    print(f"Analysing {len(photos)} photos with {args.workers} workers...")
    results = []
    for a, _ in analyze_many(photos, store, args.workers, want_thumb=False):
        results.append(a)
        print(f"\r  {len(results)}/{len(photos)}", end="", flush=True)
    results.sort(key=lambda a: a.path)
    paths = [a.path for a in results]
    labels, named, edits = store.labels_for(paths), store.names_for(paths), store.exposures_for(paths)
    names_model = store.name_model()
    preds = Rater(s, taste, kinds).predict(results, {} if args.ignore_learning else store.kinds_for(paths))

    items = []
    out.mkdir(parents=True, exist_ok=True)
    with (out / "report.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "kind", "kind_confidence", "folder", "your_rating", "predicted", "p_unsharp",
                    "sharpness", "eye_sharpness", "composition", "composition_notes", "faces", "people", "type",
                    "too_dark_ev", "exposure_fix", "source", "error"])
        for a, p in zip(results, preds):
            if p is None:
                w.writerow([a.path] + [""] * 16 + [a.error])
            elif not args.only or p.category in args.only:
                rating = labels.get(a.path, p.rating)
                mine, guess = named.get(a.path, {}), names_model.suggest(a, p.category)
                people, kind_of = (mine.get(t) or guess.get(t, []) for t in (PERSON, TYPE))
                dark = dark_ev(a, p.category)
                ev = edits.get(a.path, dark or None if args.fix_dark else None)
                items.append((a.path, rating, p.category, people + kind_of, ev))
                comp, notes = composition(a, p.category)
                w.writerow([a.path, p.category, f"{p.category_confidence:.2f}", FOLDERS[rating],
                            labels.get(a.path, ""), p.rating, f"{p.p_unsharp:.2f}", f"{a.sharpness:.2f}",
                            f"{a.sharpness_face:.2f}", f"{comp:.2f}", "; ".join(notes), a.n_faces, ", ".join(people),
                            ", ".join(kind_of), f"{dark:+.1f}" if dark else "",
                            f"{ev:+.1f}" if ev is not None else "", p.source, ""])

    print("\nKinds:", ", ".join(f"{LABELS[c]} {n}" for c in CATEGORIES if (n := sum(i[2] == c for i in items))))
    print("Ratings:", ", ".join(f"{FOLDERS[r]} {sum(i[1] == r for i in items)}" for r in FOLDERS))
    if dark_n := sum(1 for i in items if i[4]):
        print(f"Exposure corrected (XMP): {dark_n}")
    elif not args.fix_dark and (n := sum(1 for a, p in zip(results, preds) if p and dark_ev(a, p.category))):
        print(f"Too dark: {n} (see report; --fix-dark writes a correction to their XMP sidecars)")
    if errors := sum(1 for a in results if a.error):
        print(f"Unreadable: {errors} (see report)")
    print(f"Report: {out / 'report.csv'}")
    if args.dry_run:
        print("Dry run: nothing was copied or moved.")
        return 0
    action = "xmp" if args.xmp_only else "move" if args.move else "copy"
    res = sync(items, out, store.placements(), action, not args.no_xmp,
               not args.no_categories and s.group_by_category,
               record=lambda p, d: store.save_placements({p: d}),
               rename="" if args.keep_names or not (s.rename or args.name_pattern) else args.name_pattern or s.rename_pattern,
               originals={i[0]: Path(store.aliases(i[0])[-1]).stem for i in items})
    store.save_placements(res.placed)
    print(f"{res.changed} photos sorted" + (f" into {out}" if action != "xmp" else " (XMP written)"))
    for e in res.errors:
        print(f"  ERROR {e}", file=sys.stderr)
    return 1 if res.errors else 0


if __name__ == "__main__":
    sys.exit(main())

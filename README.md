# ★ RAW Sorter

Open a folder of **RAW photos** and RAW Sorter does the rest: it recognises
what each photo is, checks **sharpness and composition** itself, and
suggests **1–5 stars** or **Unsharp** per photo. Disagree with a rating or a
kind? Correct it, and the app learns your taste for next time. When you're
done, **Sort files** moves or copies everything into star folders per kind of
photo. Nothing moves before you press it.

> ### Use both tools together
> 1. **RAW Sorter** (this one) recognises and rates your photos and sorts them into folders.
> 2. [**RAW Developer**](https://github.com/FellerBuncher/RAW-Developer) turns the best ones into finished JPEGs or TIFFs.
>
> They are made to be used in conjunction: press *Develop* here and RAW Developer opens your photos, with the stars, names and
> exposure corrections you gave them. RAW Sorter also works on its own.
> Get the other one here: **<https://github.com/FellerBuncher/RAW-Developer>**

Your **photos stay on your PC**: everything runs locally, no cloud, no account, no AI service. The only
connection is the update check with GitHub, which you can turn off in the preferences (⚙).

![RAW Sorter](docs/screenshot.png)
<sub>Screenshot with synthetic test images.</sub>

## Install (Windows)

1. Download **`RAWSorter-Setup.exe`** from
   [Releases](https://github.com/FellerBuncher/RAW-Sorter/releases/latest).
2. Run it. No administrator rights and no Python needed. You get a Start-menu
   entry, a desktop shortcut (optional) and an uninstaller (*Settings → Apps*).

Windows may warn about an unknown publisher, because the installer is not
code-signed: choose *More info → Run anyway*.

**Updates** come straight from this repository's GitHub releases. At start the app checks for a newer release; *Update to
vX* in the status bar downloads `RAWSorter-Setup.exe`, installs it over the
old version and restarts. Your ratings and settings stay. Turn the check off,
or check now, in the preferences (⚙).

## What it recognises

Airshow & aviation · Birds · Animals & wildlife · Pets · Macro & insects ·
Flowers & plants · Landscape & nature · Night & astro · Portrait · People &
events · Sport · Concert & stage · Architecture & street · Cars & vehicles ·
Food & drink · Black & white · Other

A bundled image-recognition model (MobileNetV2) and a face detector run
locally; colour and brightness cues add what they can't see (black & white,
night shots, a tiny jet on a big sky).

## RAW files without an export

Did you let RAW Developer export a whole folder automatically, and delete the results you did not like? **Develop ▾ → RAW files
without an export** (`C`) compares the folder with RAW files with the folder with exported JPEGs and TIFFs, with or without
sub-folders, and shows the RAW files that have no export. **Copy** or **Move** them (all, or those you select) to another folder, and
RAW Developer opens them so you can adjust them by hand. It learns from what you change.

Photos are matched by name and by the moment they were taken, so numbers that return on another card, and
names with something added, are no problem. Sub-folders, XMP files and camera JPEGs go along, and nothing is overwritten.

## Who and what: people and aircraft types

Type names in the **Who / what** fields of the detail panel:

- **People**: `Anna, Bob`. It learns their faces (one fingerprint per face) and
  recognises them in other photos.
- **Type**: `F-4 Phantom`, `Eurofighter`, `Merlin`, or a bird species, a car
  model… It learns the look of the subject and suggests the same type for
  similar shots of the same kind (aircraft names only for aviation photos).

Name two or three photos of each, and similar photos show *Recognised: F-4
Phantom · Enter to confirm*; **Enter** (or **Space** to accept everything)
confirms it, and every confirmation makes it better. Names show on the
thumbnails, the *Who / what* list in the sidebar shows only photos of one
person or type, and the names go into the XMP keywords, so Lightroom finds
them too. All recognition runs on your PC (YuNet and SFace from OpenCV for
faces); nothing leaves it.

## File names from date, time and camera

Sorted photos are named after when they were taken, from their EXIF:
`2026-06-27_10-04-15_00_EOS 7D Mark II.CR2` (Windows does not allow `:` in file
names, so the time uses `-`). The number keeps photos from the same second
apart, 00, 01, … in the order they were shot, always as low as possible; a
camera shooting 10 frames a second uses 00–09. Photos without a date keep their
name, and nothing is ever overwritten. XMP sidecars and RAW+JPEG partners are
renamed along, and RAW Developer still finds the edits you made there.

In **Preferences → File names** you pick another format or build your own by
clicking parts (Date, Time, Nr, Camera, Make, Original name, Year … Second); an
example shows the result as you go. Untick **Rename automatically when sorting**
to rename only when you ask: a **Rename files** button then appears in the main
window (selected photos, or all in view). Command line: `--name-pattern` and
`--keep-names`.

## Full screen

Double-click a photo (or press **F** / **Enter**) to see it full screen at full
resolution. Zoom in and out with the mouse wheel (around the pointer, up to
400%) and drag to move around; a click jumps to 100% and back to the whole
photo. Browse with the arrow keys and rate with
1–5, X, 0 and Space as usual. Esc or a double-click brings you back.

## Nikon

NEF and NRW files are read like any other RAW file: rated, sorted and renamed
(`NIKON Z 8` becomes `Z 8` in the file name), with focus points as described
below. Nikon files that the built-in RAW library does not know yet, such as
the High Efficiency NEF of the Z 8 and Z 9, are shown from the full-size JPEG
preview stored in the file.

## Other cameras and lenses

Canon and Nikon come first. Support for Sony cameras is **not planned**.

Lens corrections are in [RAW Developer](https://github.com/FellerBuncher/RAW-Developer), which knows Canon, Nikon and
Sigma lenses. Other brands of lenses will be added on request:
[ask for yours](https://github.com/FellerBuncher/RAW-Developer/issues).

## Overexposure and focus points

Two checkboxes under the preview, which also work full screen:

- **Overexposure** (**O**): red where the photo is burnt out, blue where the
  shadows are solid black. This looks at the picture the camera made; the RAW
  file often still holds a little more.
- **Focus points** (**P**): boxes where the camera focused. Canon RAW files: every point used;
  Nikon: the focus area of mirrorless Z cameras and of live view shots (a DSLR's viewfinder
  does not record where its point sits).

## Dark photos: corrected without touching the RAW

The app spots photos that are too dark (not night or concert shots, those are
dark on purpose) and lists them under **Too dark** in the sidebar. The detail
panel says how much brighter they should be, for example *about +1.3 EV*.
Tick **Show corrected** to see the result, adjust the stops if you like, and
press **Correct** (with several photos selected: each gets its own suggestion).
The thumbnail shows the correction right away.

Your RAW file is never changed: the correction is written as an exposure
setting into the photo's XMP sidecar when you press *Sort files*, and Lightroom
and Camera Raw (Bridge, Photoshop) apply it when they open the RAW. **Undo**
takes it back. From the command line, `--fix-dark` does the same for every dark
photo, and `report.csv` lists how dark each one is.

## Select several photos at once

**Ctrl+click** adds photos, **Shift+click** selects a range, **Ctrl+A** all of
them. Then press `1`–`5`, `X` or `Space`, pick a kind, or type names: it applies
to every selected photo, and one `Ctrl+Z` undoes the whole group.

## How it judges a photo

Each kind is judged on what matters for it:

| Kind | Sharpness measured on | Composition check |
|---|---|---|
| Airshow, birds, wildlife, pets, sport, vehicles, macro, flowers, food | the subject | subject cut off at the edge, placement (rule of thirds / centred), balance |
| Portrait, people, concert | the eyes of the biggest face | eyes in the upper third, cut-offs, placement |
| Landscape, architecture, night | the whole frame | horizon level (architecture: also leaning verticals) |

Plus exposure (blown highlights, crushed shadows; dark is fine for night and
concerts) and subject size. The detail panel shows the scores and notes such
as *"horizon tilted 2.0°"* or *"subject cut off at the edge"*, next to a 100%
crop of the sharpest spot (or the eyes) to check focus without zooming.

A photo is **unsharp** when the part that matters is below the minimum
sharpness, or far below the sharpest shots of the same kind in that folder.
Until the app knows your taste, each kind in a folder is spread over the stars
(best 10% five stars, then 20%, 35%, 25%, 10%); once it does, your taste
decides, so a great shoot can get many five-star shots.

## Using the app

1. **Open folder…** or drag a folder onto the window. The arrow next to
   it has *Include sub-folders* and *Show JPEG and TIFF too*. Canon (CR3/CR2), Nikon,
   Fujifilm, Olympus/OM, Panasonic, Pentax, Leica, Hasselblad, DNG…
2. It analyses every photo and **suggests** a kind and 1–5 stars or Unsharp.
   Nothing is moved or copied yet.
3. **Correct** what you disagree with; the app retrains as you go.
4. Press **Sort files (N)**: it shows what will happen (how many photos, which
   folders) and after your OK copies or moves them into
   `Sorted\<kind>\<5 stars … 1 star | Unsharp>`. RAW+JPEG pairs and XMP
   sidecars stay together. Corrected something afterwards? The button counts
   the changes again, and the next click moves just those.
5. **Develop** opens *this photo* (or the ones you selected; `D`) or *the whole folder* (`Shift+D`) in
   [RAW Developer](https://github.com/FellerBuncher/RAW-Developer), with the
   photo you were looking at selected, to turn the RAW files into JPEGs.

   | Key | Action |
   |---|---|
   | `1`–`5` | give stars |
   | `X` | mark unsharp |
   | `Space` | agree with the suggestion (also learned) |
   | `0` | clear your rating |
   | `Ctrl+Z` | undo |
   | `←` `→` or `PgUp` `PgDn` | previous / next photo |
   | `O` / `P` | show overexposure / focus points |
   | `F`, `F11` or `Enter` | full screen, there `Z` is 100% and `Esc` goes back |
   | `D` / `Shift+D` | develop these photos / the whole folder in RAW Developer |
   | `C` | find the RAW files without an export |
   | `Ctrl+O` / `Ctrl+,` | open a folder / preferences |

   RAW Developer uses the same keys for the same things.

   Wrong kind? Pick the right one in the *Kind of photo* box. Select several
   photos (Ctrl/Shift+click) to change them all at once.

**Review the sorted folder**: you can also open the destination itself (for
example `D:\Sorted`, with *Include sub-folders* ticked). Photos stay where they are,
keep their ratings and analysis, and a correction moves them to their new
folder. Photos you moved yourself in Explorer are recognised too.

**Preferences** (⚙ or `Ctrl+,`): copy, move or only write ratings to XMP; destination folder;
folder per kind or just star folders; *move automatically* (off by default:
the app only suggests, you press *Sort files*);
rating mode and spread; unsharp thresholds; forget what it learned.

Ratings also go into **XMP sidecars** (with the kind and names as keywords), which
Lightroom, Bridge, Capture One, darktable and digiKam read. Unsharp = −1
(Lightroom: *Rejected*).

## Hands-free: it sorts, you only review

Once the app has learned your taste (40 star ratings; *Your taste* in the
sidebar then says *Ready for hands-free*), set an **inbox** in *Preferences →
Hands-free*, for example the folder your card reader imports to. From then on
the app opens the inbox at start, picks up new photos every 20 seconds,
analyses and rates them, and shows only **Needs review**: the photos it was
unsure about (sharp or not was close, or the kind is a guess). Correct those,
then press *Sort files*; or turn on *move automatically* in the preferences to have
the new photos sorted right away.

Without the window: `RAWSorter.exe "D:\Inbox" --watch 60` checks the folder
every minute and sorts what's new (Ctrl+C stops).

## How it learns

Every rating you give or accept trains small models on your PC (pure numpy,
milliseconds): one for *unsharp or not*, one for stars (overall, and per kind
once you rated 15 of that kind, since your portrait standard may differ from
your airshow one), and one that learns to recognise the kinds the way you see
them. Their say grows with the number of corrections, and what they learned is
kept for all future shoots.

## Where your data is stored

Only on your PC, in `%LOCALAPPDATA%\RAWSorter`: analysis cache, your ratings
and kinds, where each photo was sorted to, the learned models and the
settings. Uninstalling keeps it, so a reinstall still knows your taste; delete
the folder to remove it. `RAW_SORTER_HOME` points it elsewhere.

## Command line

The installed app sorts from the command line too (handy for scripts):

```powershell
& "$env:LOCALAPPDATA\Programs\RAW Sorter\RAWSorter.exe" "D:\Photos\Airshow 2026"
```

Options: `-o FOLDER` destination · `--move` · `--xmp-only` · `--no-xmp` ·
`--no-categories` · `--only birds sport …` · `--dry-run` · `-r` sub-folders ·
`--include-jpeg` · `--mode auto|relative|absolute` · `--blur-threshold N` ·
`--relative-blur F` · `--ignore-learning` · `--fix-dark` · `--watch SECONDS` (hands-free) ·
`-j N` processes. It uses what the
app learned, writes `report.csv` (kind, rating, sharpness, composition notes)
and, run again, moves photos whose rating changed.

## Development

```powershell
python -m pip install -e ".[dev]"
python -m pytest
python -m raw_sorter                                        # the app
powershell -ExecutionPolicy Bypass -File packaging\build.ps1   # dist\RAWSorter-Setup.exe (needs Inno Setup 6)
```

`raw_sorter/`: `loader.py` (finding files, RAW previews) · `analyze.py`
(measurements) · `classify.py` (kind of photo) · `scoring.py` (rules,
composition, combining) · `learning.py` (learned models) · `store.py` (local
database) · `organizer.py` (folders, XMP) · `compare.py` (RAW files without an export) · `cli.py` · `gui/` (PySide6 app).
`packaging/` builds the installer; GitHub Actions tests every push, builds
`RAWSorter-Setup.exe`, installs it, sorts test photos with it and uninstalls
it again. Pushing a `v*` tag publishes a release.

The bundled model (`raw_sorter/models/mobilenetv2-12.onnx`) comes from the
[ONNX Model Zoo](https://github.com/onnx/models) under the Apache 2.0 licence.

Free to use, but not to change: see [LICENSE](LICENSE). Parts made by others keep their own licences.

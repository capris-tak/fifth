# Brief for scene authors — ヤコビアン予想 explainer video

We are making a ~7 minute Japanese explainer video on the Jacobian conjecture for complete beginners,
in a 3Blue1Brown-like style with manim (Community v0.22, installed at `/opt/mvenv/bin/manim`).
Two characters talk: メイ先生 (teacher, `mei`) and タクミくん (student, `takumi`).

Everything is already prepared in `/home/user/fifth/jacobian_video/`:

- `script.json` — the narration, split into scenes (`s01_intro` … `s10_summary`) and lines. **Do not edit it**:
  the audio is already synthesized from it.
- `audio/<scene>_<NN>.wav`, `durations.json` — per-line Japanese voice audio and its length in seconds.
- `common.py` — **read it first.** It provides `NarratedScene` (subtitles, two lip-synced characters at the
  bottom, chapter chip at top-left, timing), the palette (`INK, MUTED, ACCENT, C_X, C_Y, C_GOOD, C_BAD, C_GRID,
  PANEL`), `jp(text, size)` for Japanese text (Noto Sans CJK JP), `tex(...)` for LaTeX math (LaTeX works),
  `panel(mob)` for a rounded background card, and `grid_plane(...)`.
  Do not edit `common.py`; if you truly need a helper, define it in your own scene file.
- `manim.cfg` — 1920x1080, 30 fps.

## How a scene is written

```python
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *

class S02Maps(NarratedScene):
    SCENE_ID = "s02_maps"
    CHAPTER = "第1章"
    def build(self):
        with self.line(0):          # starts audio for line 0 and shows its subtitle
            self.play(...)          # animate while it is spoken
        with self.line(1) as d:     # d = audio length of this line in seconds
            self.play(..., run_time=d * 0.6)
```

`with self.line(i)` waits automatically at the end until the audio of line i has finished (+0.3 s), so
animations shorter than the speech are fine. Animations *longer* than the line just delay the next line —
avoid long overruns (keep the total animation time inside a line ≲ its duration + 1 s), otherwise silence gaps
appear. Every line of the scene must be used, in order, exactly once. Visuals should change in step with what
is being said in that line — read the line text in `script.json` and illustrate exactly that.

## Layout and style rules

- Visual content must stay inside x ∈ [-6.8, 6.8], y ∈ [-2.25, 3.3]. The bottom strip is the subtitle bar
  with the characters, the top-left corner has the chapter chip. Never cover those.
- Dark background. Use the palette constants; x-related things in `C_X` (blue), y-related in `C_Y` (pink),
  emphasis `ACCENT` (yellow), "ok/invertible" `C_GOOD`, "fold/not invertible" `C_BAD`.
- Japanese text: `jp("...", size=...)` (size 28–60 typical). Math: `tex(r"...")`. Do not put Japanese inside
  `MathTex`. Keep on-screen text short — the subtitles already carry the sentences; on screen show keywords,
  formulas and pictures.
- Make it *visual and moving*: grids that deform (`plane.prepare_for_nonlinear_transform()` then
  `ApplyPointwiseFunction`), arrows, highlighted boxes (`SurroundingRectangle`), `TransformMatchingTex`,
  `Indicate`, `Circumscribe`, `ValueTracker` + `always_redraw`, camera-like zooms via scaling groups, etc.
  Clean transitions: fade out old content before new content, no overlapping clutter.
- Beginner-friendly: one idea at a time; never show a formula without visual meaning.
- Each scene starts from an empty content area (the chrome is added automatically) and should end by fading
  out its content during or after its last line so scenes cut together cleanly.

## Workflow

1. Write `scenes/<scene_id>.py` (one class per file, class name given in your task).
2. Fast check: `cd /home/user/fifth/jacobian_video && /opt/mvenv/bin/manim -ql --disable_caching scenes/<file>.py <Class>`.
   Extract frames with ffmpeg (e.g. one per line start) and **look at them with the Read tool**; fix overlaps,
   text running off-screen, illegible sizes, elements covering the subtitle bar, and timing gaps.
   Iterate until it looks good.
3. Final render: `/opt/mvenv/bin/manim --disable_caching -r 1920,1080 --fps 30 scenes/<file>.py <Class>`
   then copy the result to `renders/<scene_id>.mp4` (create `renders/` if needed). Check with ffprobe that it has
   an audio stream and that its duration is close to the sum of the line durations (+ small overhead).
4. Delete your scratch `media/` subfolders for low-quality renders if large. Don't touch other agents' files.
   Don't commit or push — the coordinator does that.

Report back: the files you wrote, the final duration of each render, and anything you were unsure about.

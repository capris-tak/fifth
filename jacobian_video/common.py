"""Shared look & feel + narration timing for every scene of the Jacobian video.

Usage in a scene file (scenes/sXX_*.py):

    from common import *

    class S02Maps(NarratedScene):
        SCENE_ID = "s02_maps"
        CHAPTER = "第1章"
        def build(self):
            with self.line(0):              # plays audio line 0 + subtitle
                self.play(Write(...))       # animations run while it speaks
            with self.line(1, min_time=3):  # pads so the line lasts >= its audio
                ...

Content area (keep visuals inside): x in [-6.8, 6.8], y in [CONTENT_BOTTOM, 3.3].
The bottom strip (y < -2.35) is reserved for subtitles and the two characters.
"""
from __future__ import annotations

import contextlib
import json
import pathlib
import wave

import numpy as np
from manim import *  # noqa: F401,F403

ROOT = pathlib.Path(__file__).resolve().parent
SCRIPT = json.loads((ROOT / "script.json").read_text())
DURATIONS = json.loads((ROOT / "durations.json").read_text())
SCENES = {s["id"]: s for s in SCRIPT["scenes"]}

# ---------------------------------------------------------------- palette
BG = "#0E1424"
PANEL = "#18213A"
INK = "#EAF0FF"         # main text
MUTED = "#8C9BC0"       # secondary text
ACCENT = "#FFD166"      # yellow highlight
C_X = "#5EC8F2"         # colour for x / first coordinate
C_Y = "#FF7AA2"         # colour for y / second coordinate
C_GOOD = "#6EE7A8"      # "invertible / ok"
C_BAD = "#FF6B6B"       # "fold / not invertible"
C_GRID = "#4A6FA5"
MEI = SCRIPT["speakers"]["mei"]["color"]
TAKUMI = SCRIPT["speakers"]["takumi"]["color"]

JP_FONT = "Noto Sans CJK JP"
CONTENT_BOTTOM = -2.25
SUB_Y = -3.25
GAP = 0.30  # silence after each line

config.background_color = BG


def jp(text: str, size: float = 34, color=INK, weight=MEDIUM, **kw) -> Text:
    """Japanese text with the house font. size is in Pango points (≈ px/2.6)."""
    return Text(text, font=JP_FONT, font_size=size, color=color, weight=weight, **kw)


def tex(*s, color=INK, **kw) -> MathTex:
    return MathTex(*s, color=color, **kw)


def panel(mob: Mobject, buff=0.3, color=PANEL, stroke=MUTED, corner=0.18) -> RoundedRectangle:
    r = RoundedRectangle(corner_radius=corner, width=mob.width + 2 * buff, height=mob.height + 2 * buff,
                         fill_color=color, fill_opacity=0.92, stroke_color=stroke, stroke_width=1.5)
    r.move_to(mob)
    return r


def _wrap(text: str, width: int = 27) -> str:
    """Wrap Japanese at <=width chars, preferring to break after punctuation."""
    if "\n" in text:  # explicit break positions from script.json
        return text
    if len(text) <= width:
        return text
    best = None
    for i in range(min(width, len(text) - 4), max(8, len(text) - width) - 1, -1):
        if text[i - 1] in "、。！？…」）":
            best = i
            break
    if best is None:
        best = min(width, (len(text) + 1) // 2)
    return text[:best] + "\n" + _wrap(text[best:], width)


def _envelope(path: pathlib.Path, fps: int = 60) -> np.ndarray:
    with wave.open(str(path)) as w:
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(float)
    hop = sr // fps
    n = len(data) // hop
    rms = np.sqrt((data[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    rms /= (rms.max() + 1e-9)
    return np.clip(rms * 1.4, 0, 1)


class Character(VGroup):
    """A simple flat avatar with lip-sync (mouth driven by the audio envelope) and blinking."""

    def __init__(self, who: str, **kw):
        super().__init__(**kw)
        col = MEI if who == "mei" else TAKUMI
        self.who = who
        ring = Circle(radius=0.52, stroke_color=col, stroke_width=5, fill_color=PANEL, fill_opacity=1)
        face = Circle(radius=0.40, fill_color="#FFE3CF", fill_opacity=1, stroke_width=0)
        if who == "mei":
            hair = VGroup(
                Sector(radius=0.44, angle=PI, start_angle=0, fill_color="#5B3A6E", fill_opacity=1, stroke_width=0)
                .shift(UP * 0.06),
                Circle(radius=0.12, fill_color="#5B3A6E", fill_opacity=1, stroke_width=0).move_to([0.36, 0.30, 0]),
                Circle(radius=0.12, fill_color="#5B3A6E", fill_opacity=1, stroke_width=0).move_to([-0.36, 0.30, 0]),
            )
            glasses = VGroup()
        else:
            hair = VGroup(
                Sector(radius=0.43, angle=PI, start_angle=0, fill_color="#2F3B55", fill_opacity=1, stroke_width=0)
                .shift(UP * 0.08),
                Triangle(fill_color="#2F3B55", fill_opacity=1, stroke_width=0).scale(0.12).move_to([0.12, 0.36, 0]),
            )
            glasses = VGroup()
        self.eyes = VGroup(*[Ellipse(width=0.07, height=0.11, fill_color="#26304A", fill_opacity=1, stroke_width=0)
                             .move_to([dx, -0.02, 0]) for dx in (-0.14, 0.14)])
        cheeks = VGroup(*[Ellipse(width=0.1, height=0.05, fill_color=col, fill_opacity=0.55, stroke_width=0)
                          .move_to([dx, -0.12, 0]) for dx in (-0.24, 0.24)])
        self.mouth = Ellipse(width=0.13, height=0.03, fill_color="#B5475E", fill_opacity=1, stroke_width=0) \
            .move_to([0, -0.2, 0])
        name = jp(SCRIPT["speakers"][who]["name"], size=17, color=col).next_to(ring, DOWN, buff=0.06)
        self.ring = ring
        self.add(ring, face, hair, glasses, cheeks, self.eyes, self.mouth, name)
        self.mouth_level = 0.0
        self.blink_phase = np.random.default_rng(1 if who == "mei" else 2).uniform(0, 3)


class NarratedScene(Scene):
    SCENE_ID: str = ""
    CHAPTER: str = ""        # e.g. "第1章" shown in the top-left chip; "" hides the chip
    SHOW_CHARACTERS = True

    # ------------------------------------------------------------ setup
    def construct(self):
        self.meta = SCENES[self.SCENE_ID]
        self.durs = DURATIONS[self.SCENE_ID]
        self._sub = None
        self._speech = []  # (start, end, who, envelope)
        self._clock = 0.0
        self._setup_chrome()
        self.build()
        self._finish()

    def build(self):  # override
        raise NotImplementedError

    @property
    def now(self) -> float:
        return self.renderer.time

    def _setup_chrome(self):
        bar = Rectangle(width=config.frame_width + 0.2, height=1.75, fill_color="#0A0F1C", fill_opacity=0.94,
                        stroke_width=0).move_to([0, SUB_Y, 0])
        line = Line(LEFT * 7.2, RIGHT * 7.2, stroke_color=MUTED, stroke_width=1, stroke_opacity=0.5) \
            .move_to([0, SUB_Y + 0.875, 0])
        self.chrome = VGroup(bar, line)
        self.add(self.chrome)
        self.chars = {}
        if self.SHOW_CHARACTERS:
            for who, x in (("mei", -6.35), ("takumi", 6.35)):
                c = Character(who).move_to([x, SUB_Y + 0.08, 0])
                c.add_updater(self._make_char_updater(c))
                self.chars[who] = c
                self.add(c)
        if self.CHAPTER is not None and self.meta.get("title"):
            t = jp(f"{self.CHAPTER}  {self.meta['title']}" if self.CHAPTER else self.meta["title"],
                   size=20, color=MUTED)
            t.to_corner(UL, buff=0.28)
            self.chip = t
            self.add(t)

    def _make_char_updater(self, c: Character):
        def upd(m, dt):
            t = self.renderer.time
            target = 0.0
            speaking = False
            for (s, e, who, env) in self._speech:
                if who == c.who and s <= t < e:
                    speaking = True
                    k = int((t - s) * 60)
                    if 0 <= k < len(env):
                        target = env[k]
            c.mouth_level += (target - c.mouth_level) * 0.6
            c.mouth.stretch_to_fit_height(0.03 + 0.17 * c.mouth_level)
            c.mouth.stretch_to_fit_width(0.13 + 0.03 * c.mouth_level)
            c.mouth.move_to(c.ring.get_center() + DOWN * 0.2)
            ph = (t + c.blink_phase) % 3.4
            c.eyes.stretch_to_fit_height(0.015 if ph < 0.12 else 0.11)
            c.eyes.move_to(c.ring.get_center() + DOWN * 0.02)
            c.ring.set_stroke(width=8 if speaking else 4, opacity=1 if speaking else 0.55)
        return upd

    # ------------------------------------------------------------ narration
    @contextlib.contextmanager
    def line(self, i: int, min_time: float = 0.0, keep_sub: bool = False):
        """Play narration line i while the body runs. Afterwards waits until the audio ends (+GAP)."""
        ln = self.meta["lines"][i]
        dur = self.durs[i]
        wav = ROOT / "audio" / f"{self.SCENE_ID}_{i:02d}.wav"
        start = self.now
        self.add_sound(str(wav))
        self._speech.append((start, start + dur, ln["sp"], _envelope(wav)))
        self._show_sub(ln)
        yield dur
        target = start + max(dur + GAP, min_time)
        rest = target - self.now
        if rest > 1 / config.frame_rate:
            self.wait(rest)

    def remaining(self, i_start: float, i: int) -> float:
        """Seconds left in line i given the time the line started."""
        return max(0.0, i_start + self.durs[i] - self.now)

    def _show_sub(self, ln):
        col = MEI if ln["sp"] == "mei" else TAKUMI
        txt = jp(_wrap(ln["text"]), size=30, color=INK, line_spacing=0.9)
        if txt.width > 11.2:
            txt.scale_to_fit_width(11.2)
        txt.move_to([0, SUB_Y, 0])
        accent = Line(UP * 0.35, DOWN * 0.35, stroke_color=col, stroke_width=6).next_to(txt, LEFT, buff=0.25)
        new = VGroup(accent, txt)
        if self._sub is not None:
            self.remove(self._sub)
        self.add(new)
        self._sub = new

    def _finish(self):
        self.wait(0.4)


def grid_plane(x_range=(-4, 4, 1), y_range=(-3, 3, 1), **kw) -> NumberPlane:
    """A NumberPlane styled for rubber-sheet deformations (call .prepare_for_nonlinear_transform())."""
    p = NumberPlane(x_range=x_range, y_range=y_range,
                    background_line_style={"stroke_color": C_GRID, "stroke_width": 2, "stroke_opacity": 0.8},
                    faded_line_ratio=1, **kw)
    return p

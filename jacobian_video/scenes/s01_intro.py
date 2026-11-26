import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *


def _wobble(t):
    """Gentle rubber-sheet warp, parameter t in [0,1]."""
    def f(p):
        x, y, _ = p
        return np.array([x + 0.25 * t * np.sin(0.7 * y + 0.4),
                         y + 0.25 * t * np.sin(0.6 * x - 0.3), 0])
    return f


class S01Intro(NarratedScene):
    SCENE_ID = "s01_intro"
    CHAPTER = ""

    def build(self):
        # background grid, faint, softly deforming
        bg = grid_plane(x_range=(-8, 8, 1), y_range=(-5, 5, 1))
        bg.set_stroke(opacity=0.35).set_fill(opacity=0)
        bg.prepare_for_nonlinear_transform()
        base = bg.copy()
        tw = ValueTracker(0)
        bg.add_updater(lambda m: m.become(base.copy().apply_function(
            lambda p: np.array([p[0] + 0.28 * np.sin(0.6 * p[1] + tw.get_value()),
                                p[1] + 0.28 * np.sin(0.5 * p[0] - 0.8 * tw.get_value()), 0]))))
        self.add(bg)
        self.bring_to_front(self.chrome, *self.chars.values())

        title = jp("ヤコビアン予想", size=110, color=INK, weight=BOLD)
        sub = jp("Jacobian Conjecture", size=40, color=ACCENT)
        title.move_to(UP * 1.2)
        sub.next_to(title, DOWN, buff=0.35)
        uline = Line(LEFT, RIGHT, color=ACCENT, stroke_width=4).set_width(title.width * 0.9)
        uline.next_to(sub, DOWN, buff=0.25)

        # ---------- line 0
        with self.line(0) as d:
            self.play(Write(title), tw.animate.increment_value(1.2), run_time=2.2)
            self.play(FadeIn(sub, shift=UP * 0.2), Create(uline), tw.animate.increment_value(1.0), run_time=1.5)
            self.play(tw.animate.increment_value(1.8), run_time=d - 3.7 - 0.1, rate_func=linear)

        # ---------- line 1: student puzzled
        q = jp("？", size=90, color=TAKUMI).next_to(title, RIGHT, buff=0.3).shift(UP * 0.4)
        with self.line(1) as d:
            self.play(FadeIn(q, scale=0.5), tw.animate.increment_value(0.6), run_time=0.8)
            self.play(Wiggle(q), tw.animate.increment_value(1.4), run_time=1.6)
            self.play(tw.animate.increment_value(0.8), run_time=max(0.2, d - 2.5), rate_func=linear)

        # ---------- line 2: rubber sheet
        head = VGroup(title, sub, uline)
        sheet = grid_plane(x_range=(-3, 3, 0.5), y_range=(-1.5, 1.5, 0.5),
                           x_length=5.6, y_length=2.8)
        sheet.background_lines.set_stroke(C_X, 2.5, 0.9)
        sheet.faded_lines.set_stroke(C_X, 2.5, 0.9)
        sheet.axes.set_stroke(C_Y, 3)
        sheet.prepare_for_nonlinear_transform()
        frame = Rectangle(width=5.6, height=2.8, stroke_color=INK, stroke_width=3)
        sheet_g = VGroup(sheet, frame).move_to(DOWN * 0.6)
        lab = jp("ゴムシート", size=40, color=ACCENT).next_to(sheet_g, UP, buff=0.25)
        c = sheet_g.get_center()

        def stretch(p):
            x, y = p[0] - c[0], p[1] - c[1]
            return c + np.array([x * (1 + 0.12 * y) + 0.15 * np.sin(1.4 * y),
                                 y * 1.15 + 0.25 * np.sin(1.1 * x), 0])

        def squash(p):
            x, y = p[0] - c[0], p[1] - c[1]
            return c + np.array([x * 0.85 + 0.35 * np.sin(0.9 * y), y * 0.8 - 0.2 * np.cos(1.2 * x), 0])

        with self.line(2) as d:
            self.play(head.animate.scale(0.45).to_edge(UP, buff=0.25), FadeOut(q),
                      tw.animate.increment_value(0.6), run_time=1.0)
            self.play(FadeIn(sheet_g, shift=UP * 0.3), FadeIn(lab), run_time=0.8)
            self.play(ApplyPointwiseFunction(stretch, sheet_g), run_time=1.6)
            self.play(ApplyPointwiseFunction(squash, sheet_g), run_time=1.6)

        # ---------- line 3: 1939 -> 80+ years, unsolved
        with self.line(3) as d:
            self.play(FadeOut(sheet_g), FadeOut(lab), run_time=0.6)
            tl = NumberLine(x_range=[1930, 2030, 10], length=11, color=MUTED,
                            include_numbers=False, stroke_width=3).move_to(DOWN * 0.2)
            ticks_lab = VGroup(*[jp(str(y), size=22, color=MUTED).next_to(tl.n2p(y), DOWN, buff=0.2)
                                 for y in range(1960, 2030, 20)])
            p0 = tl.n2p(1939)
            dot0 = Dot(p0, color=ACCENT, radius=0.12)
            y39 = jp("1939", size=40, color=ACCENT, weight=BOLD).next_to(dot0, DOWN, buff=0.3)
            self.play(Create(tl), FadeIn(ticks_lab), run_time=0.9)
            self.play(FadeIn(dot0, scale=2), Write(y39), run_time=0.8)

            yr = ValueTracker(1939)
            bar = always_redraw(lambda: Line(p0, tl.n2p(yr.get_value()), color=ACCENT, stroke_width=8))
            head_dot = always_redraw(lambda: Dot(tl.n2p(yr.get_value()), color=INK, radius=0.1))
            counter = always_redraw(lambda: jp(str(int(round(yr.get_value()))), size=44,
                                               color=INK, weight=BOLD)
                                    .next_to(tl.n2p(yr.get_value()), UP, buff=0.35))
            years = always_redraw(lambda: VGroup(
                jp(f"{int(round(yr.get_value())) - 1939}", size=70, color=ACCENT, weight=BOLD),
                jp("年", size=44, color=ACCENT)).arrange(RIGHT, buff=0.1, aligned_edge=DOWN)
                .move_to(UP * 1.9))
            self.add(bar, head_dot, counter, years)
            self.play(yr.animate.set_value(2026),
                      run_time=3.2, rate_func=smooth)
            people = VGroup(*[jp(s, size=30, color=MUTED) for s in ("挑戦", "挑戦", "挑戦", "挑戦")])
            for k, ppl in enumerate(people):
                ppl.move_to(tl.n2p(1960 + 16 * k) + DOWN * 1.15)
            stamp = jp("未解決", size=80, color=C_BAD, weight=BOLD)
            box = SurroundingRectangle(stamp, color=C_BAD, buff=0.2, stroke_width=6, corner_radius=0.1)
            st = VGroup(stamp, box).rotate(-12 * DEGREES).move_to([-3.9, 1.55, 0])
            self.play(LaggedStart(*[FadeIn(pp, shift=UP * 0.2) for pp in people], lag_ratio=0.2), run_time=1.0)
            self.play(FadeIn(st, scale=1.8), run_time=0.5, rate_func=rush_into)
            self.play(Indicate(st, color=C_BAD, scale_factor=1.08), run_time=0.8)
            self.timeline = VGroup(tl, ticks_lab, dot0, y39, bar, head_dot, counter, years, people, st)

        # ---------- line 4: excitement, then fade out
        with self.line(4) as d:
            for m in (bar, head_dot, counter, years):
                m.clear_updaters()
            sparks = VGroup(*[Star(n=4, outer_radius=0.22, inner_radius=0.07, color=ACCENT,
                                   fill_opacity=1, stroke_width=0).move_to(head.get_center() + v)
                              for v in (LEFT * 3.0 + UP * 0.2, RIGHT * 3.0 + DOWN * 0.1,
                                        RIGHT * 2.4 + UP * 0.5, LEFT * 2.2 + DOWN * 0.4)])
            self.play(Indicate(years, color=ACCENT, scale_factor=1.3),
                      LaggedStart(*[FadeIn(s, scale=0.2) for s in sparks], lag_ratio=0.15),
                      tw.animate.increment_value(0.8), run_time=1.2)
            self.play(Rotate(sparks, angle=PI / 2, about_point=head.get_center()), tw.animate.increment_value(0.6),
                      run_time=0.9)
            bg.clear_updaters()
            self.play(FadeOut(self.timeline), FadeOut(head), FadeOut(sparks), FadeOut(bg), run_time=1.0)

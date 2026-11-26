import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *


def chip(label_mob, color=INK, w=None):
    r = RoundedRectangle(corner_radius=0.15, width=w or label_mob.width + 0.5, height=0.8,
                         fill_color=PANEL, fill_opacity=1, stroke_color=color, stroke_width=3)
    return VGroup(r, label_mob.move_to(r))


def complex_icon():
    ax = Axes(x_range=(-1.5, 1.5, 1), y_range=(-1.5, 1.5, 1), x_length=2.0, y_length=2.0,
              axis_config={"stroke_color": MUTED, "stroke_width": 2, "include_ticks": False, "tip_length": 0.15})
    re = tex(r"\mathrm{Re}", color=MUTED).scale(0.5).next_to(ax.x_axis.get_end(), DOWN, buff=0.08)
    im = tex(r"\mathrm{Im}", color=MUTED).scale(0.5).next_to(ax.y_axis.get_end(), LEFT, buff=0.08)
    p = ax.c2p(0.9, 0.7)
    dot = Dot(p, color=ACCENT, radius=0.07)
    vec = Line(ax.c2p(0, 0), p, color=ACCENT, stroke_width=3)
    lbl = tex("a+bi", color=ACCENT).scale(0.55).next_to(dot, UR, buff=0.04)
    big = tex(r"\mathbb{C}", color=ACCENT).scale(1.4).next_to(ax, LEFT, buff=0.25).shift(UP * 0.5)
    return VGroup(ax, re, im, vec, dot, lbl, big)


class S08Conjecture(NarratedScene):
    SCENE_ID = "s08_conjecture"
    CHAPTER = "第7章"

    def build(self):
        # ---------------- line 0: what about the converse?
        with self.line(0) as d:
            left = jp("元に戻せる", size=46, color=C_GOOD)
            imp = tex(r"\Longrightarrow").scale(1.6)
            right = VGroup(jp("ヤコビアンは", size=38), jp("0でない定数", size=46, color=ACCENT)).arrange(DOWN, buff=0.12)
            stmt = VGroup(left, imp, right).arrange(RIGHT, buff=0.5).move_to([0, 0.7, 0])
            self.play(FadeIn(stmt), run_time=0.6)
            imp2 = tex(r"\Longleftarrow", color=ACCENT).scale(1.6).move_to(imp)
            self.play(Transform(imp, imp2), run_time=0.8)
            q = jp("？", size=110, color=ACCENT, weight=BOLD).next_to(imp, UP, buff=0.15)
            self.play(FadeIn(q, scale=2), run_time=0.5)
            self.play(Wiggle(q), run_time=0.8)

        # ---------------- line 1: that's the Jacobian conjecture
        with self.line(1) as d:
            title = jp("ヤコビアン予想", size=84, color=ACCENT, weight=BOLD).move_to([0, 0.6, 0])
            self.play(FadeOut(VGroup(stmt, q), shift=UP * 0.3), run_time=0.5)
            self.play(Write(title), run_time=1.1)
            self.play(Flash(title.get_corner(UR), color=ACCENT, line_length=0.4, flash_radius=0.3), run_time=0.6)

        # ---------------- line 2: the official statement
        with self.line(2) as d:
            small_title = jp("ヤコビアン予想", size=30, color=ACCENT, weight=BOLD).move_to([0, 3.05, 0])
            self.play(Transform(title, small_title), run_time=0.7)
            r1 = VGroup(tex(r"F:\ \mathbb{C}^n \to \mathbb{C}^n", color=INK).scale(1.0),
                        jp("が 多項式の写像", size=32)).arrange(RIGHT, buff=0.25)
            r2 = VGroup(jp("で", size=32), tex(r"\det J_F", color=C_X).scale(1.0),
                        jp("が どこでも", size=32), jp("0でない定数", size=34, color=ACCENT)).arrange(RIGHT, buff=0.2)
            r3 = tex(r"\Longrightarrow", color=ACCENT).scale(1.3)
            r4 = VGroup(tex("F").scale(1.0), jp("は", size=32), jp("多項式の逆写像", size=34, color=C_GOOD),
                        jp("を持つ", size=32)).arrange(RIGHT, buff=0.2)
            body = VGroup(r1, r2, r3, r4).arrange(DOWN, buff=0.28)
            body.scale(0.9).move_to([0, 1.25, 0])
            bg = panel(body, buff=0.35)
            self.play(FadeIn(bg), FadeIn(r1, shift=RIGHT * 0.2), run_time=1.0)
            self.wait(0.8)
            self.play(FadeIn(r2, shift=RIGHT * 0.2), run_time=1.0)
            self.wait(1.0)
            self.play(GrowFromCenter(r3), run_time=0.5)
            self.play(FadeIn(r4, shift=RIGHT * 0.2), run_time=0.9)
            self.play(Circumscribe(r4[2], color=C_GOOD), run_time=1.0)
        statement = VGroup(bg, body)

        # ---------------- line 3: any number of variables; complex numbers
        with self.line(3) as d:
            labels = ["n=1", "n=2", "n=3", r"\cdots", "n"]
            chips = VGroup(*[chip(tex(l).scale(0.85), color=MUTED, w=1.35) for l in labels]).arrange(RIGHT, buff=0.3)
            chips.move_to([-1.3, -0.95, 0])
            nn = r1[0]
            self.play(Indicate(VGroup(*nn[0][2:4], *nn[0][-2:]), color=ACCENT), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in chips], lag_ratio=0.25), run_time=1.6)
            cplx = complex_icon().move_to([5.3, -0.85, 0])
            self.wait(max(0.1, d * 0.5 - 2.4))
            self.play(FadeIn(cplx[:3]), Write(cplx[-1]), run_time=0.8)
            self.play(Create(cplx[3]), FadeIn(cplx[4]), FadeIn(cplx[5]), run_time=0.7)

        # ---------------- line 4: n=1 easy, n>=2 unknown
        with self.line(4) as d:
            ok = jp("✓ かんたん", size=26, color=C_GOOD).next_to(chips[0], DOWN, buff=0.18)
            self.play(chips[0][0].animate.set_stroke(C_GOOD), FadeIn(ok, shift=UP * 0.1), run_time=0.7)
            rest = chips[1:]
            self.play(*[c[0].animate.set_stroke(C_BAD) for c in rest], run_time=0.6)
            brace = Brace(rest, DOWN, color=C_BAD, buff=0.1)
            un = jp("未解決", size=30, color=C_BAD, weight=BOLD).next_to(brace, DOWN, buff=0.08)
            self.play(GrowFromCenter(brace), FadeIn(un), run_time=0.8)
            self.play(Indicate(un, color=C_BAD), run_time=0.8)

        # ---------------- line 5: even 2 variables is open!
        with self.line(5) as d:
            two = chips[1]
            self.play(FadeOut(VGroup(statement, title, cplx, ok, brace, un, chips[0], *chips[2:])), run_time=0.6)
            self.play(two.animate.scale(1.6).move_to([0, 2.0, 0]), run_time=0.6)
            big = VGroup(jp("たった 2変数でも", size=52),
                         jp("未解決", size=110, color=C_BAD, weight=BOLD)).arrange(DOWN, buff=0.25)
            big.move_to([0, -0.2, 0])
            self.play(FadeIn(big[0], shift=UP * 0.2), run_time=0.6)
            self.play(FadeIn(big[1], scale=2.5), run_time=0.5)
            self.play(Wiggle(big[1], scale_value=1.15), Flash(big[1], color=C_BAD, line_length=0.5,
                                                                flash_radius=big[1].width / 2 + 0.2), run_time=1.0)
            self.wait(max(0.1, d - 3.9))
            self.play(FadeOut(VGroup(two, big)), run_time=0.6)

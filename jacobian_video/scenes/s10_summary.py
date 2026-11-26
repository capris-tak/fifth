import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *

CARD_W, CARD_H = 4.1, 3.9
CARD_Y = 0.55


def recap_card(x, title, title_color, stroke):
    bg = RoundedRectangle(corner_radius=0.2, width=CARD_W, height=CARD_H, fill_color=PANEL, fill_opacity=0.95,
                          stroke_color=stroke, stroke_width=2.5).move_to([x, CARD_Y, 0])
    t = jp(title, size=30, color=title_color, weight=BOLD).move_to(bg.get_top() + DOWN * 0.45)
    return bg, t


def warp(p):
    x, y, z = p
    return np.array([x + 0.18 * y * y, y + 0.22 * x * x - 0.2, 0])


class S10Summary(NarratedScene):
    SCENE_ID = "s10_summary"
    CHAPTER = ""  # title is already "まとめ"; "まとめ" here would show "まとめ  まとめ"

    def build(self):
        xs = [-4.45, 0, 4.45]
        with self.line(0):
            head = jp("まとめ", size=44, color=ACCENT, weight=BOLD).move_to([0, 3.0, 0])
            self.play(FadeIn(head, shift=DOWN * 0.2), run_time=0.7)

        # 1: Jacobian = stretch factor
        with self.line(1) as d:
            bg1, t1 = recap_card(xs[0], "ヤコビアン", C_X, C_X)
            plane = grid_plane(x_range=(-2, 2, 0.5), y_range=(-2, 2, 0.5),
                               x_length=2.2, y_length=2.2, axis_config={"stroke_opacity": 0})
            plane.move_to([xs[0], CARD_Y - 0.2, 0])
            sq = Square(side_length=0.55, fill_color=ACCENT, fill_opacity=0.5, stroke_color=ACCENT,
                        stroke_width=2).move_to(plane.c2p(0.25, 0.25))
            icon = VGroup(plane, sq)
            cap1 = jp("＝ 伸び率", size=30, color=INK).move_to(bg1.get_bottom() + UP * 0.45)
            self.play(FadeIn(bg1), FadeIn(t1), run_time=0.6)
            self.play(Create(plane), FadeIn(sq), run_time=0.9)
            c = plane.get_center().copy()
            s = plane.get_width() / 4
            def f(p):
                q = (p - c) / s
                return c + warp(q) * s * 0.85
            plane.prepare_for_nonlinear_transform()
            sq.insert_n_curves(20)
            self.play(ApplyPointwiseFunction(f, icon), run_time=1.8)
            self.play(FadeIn(cap1, shift=UP * 0.15), Indicate(sq, color=ACCENT), run_time=1.0)

        # 2: invertible => det const != 0, proven
        with self.line(2):
            bg2, t2 = recap_card(xs[1], "証明済み ✓", C_GOOD, C_GOOD)
            a = jp("元に戻せる", size=28, color=INK)
            arr = tex(r"\Downarrow", color=C_GOOD).scale(1.3)
            b = tex(r"\det J = c \neq 0", color=INK).scale(1.0)
            body = VGroup(a, arr, b).arrange(DOWN, buff=0.22).move_to([xs[1], CARD_Y - 0.25, 0])
            self.play(FadeIn(bg2), FadeIn(t2), run_time=0.6)
            self.play(FadeIn(a), run_time=0.6)
            self.play(GrowFromEdge(arr, UP), Write(b), run_time=1.2)
            self.play(Circumscribe(t2, color=C_GOOD), run_time=1.2)

        # 3: converse? unsolved
        with self.line(3):
            bg3, t3 = recap_card(xs[2], "未解決 ？", ACCENT, ACCENT)
            a3 = jp("元に戻せる", size=28, color=INK)
            arr3 = tex(r"\Uparrow", color=C_BAD).scale(1.3)
            q3 = jp("？", size=36, color=C_BAD, weight=BOLD).next_to(arr3, RIGHT, buff=0.12)
            b3 = tex(r"\det J = c \neq 0", color=INK)
            body3 = VGroup(a3, VGroup(arr3, q3), b3).arrange(DOWN, buff=0.22).move_to([xs[2], CARD_Y - 0.25, 0])
            self.play(FadeIn(bg3), FadeIn(t3), run_time=0.6)
            self.play(FadeIn(b3), run_time=0.6)
            self.play(GrowFromEdge(arr3, DOWN), FadeIn(q3, scale=1.5), FadeIn(a3), run_time=1.2)
            self.play(Indicate(t3, color=ACCENT), bg3.animate.set_stroke(width=5), run_time=1.0)

        cards = VGroup(head, bg1, t1, icon, cap1, bg2, t2, body, bg3, t3, body3)

        # 4: Takumi
        with self.line(4):
            self.play(Wiggle(VGroup(bg3, t3, body3), scale_value=1.06), run_time=1.4)
            sparks = VGroup(*[Star(n=4, outer_radius=0.16, inner_radius=0.05, color=ACCENT, fill_opacity=1)
                              .move_to(bg3.get_corner(v) + 0.1 * v) for v in (UL, UR, DR, DL)])
            self.play(LaggedStart(*[SpinInFromNothing(s) for s in sparks], lag_ratio=0.2), run_time=1.0)

        # 5: thanks + credits
        with self.line(5, min_time=self.durs[5] + 2.3):
            self.play(FadeOut(cards), FadeOut(sparks), run_time=0.7)
            thanks = jp("ご視聴ありがとうございました", size=60, color=INK, weight=BOLD).move_to([0, 1.7, 0])
            credits = VGroup(
                jp("音声: Open JTalk / HTS Voice “Mei”, “Takumi”", size=20, color=MUTED),
                jp("(MMDAgent, Nagoya Institute of Technology, CC BY 3.0)", size=20, color=MUTED),
                jp("アニメーション: Manim Community", size=20, color=MUTED),
                jp("BGM: オリジナル（自動生成）", size=20, color=MUTED),
            ).arrange(DOWN, buff=0.16).move_to([0, -0.85, 0])
            rule = Line(LEFT * 3, RIGHT * 3, stroke_color=MUTED, stroke_width=1.5, stroke_opacity=0.6) \
                .next_to(credits, UP, buff=0.3)
            self.play(Write(thanks), run_time=1.4)
            self.play(Create(rule), FadeIn(credits, shift=UP * 0.15), run_time=0.9)
        self.play(FadeOut(VGroup(thanks, credits, rule)), run_time=0.8)

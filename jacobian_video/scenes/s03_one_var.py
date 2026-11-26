import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *

U = 1.7            # screen units per math unit (same on both lines, so lengths are comparable)
TOP_Y = 1.75
BOT_Y = -1.05


def xcol(x, lo=-2.5, hi=2.5):
    a = (np.clip(x, lo, hi) - lo) / (hi - lo)
    return interpolate_color(ManimColor(C_Y), ManimColor(C_X), a)


class S03OneVar(NarratedScene):
    SCENE_ID = "s03_one_var"
    CHAPTER = "第2章"

    def make_lines(self, out_range):
        top = NumberLine(x_range=[-3, 3, 1], unit_size=U, color=MUTED, stroke_width=3,
                         include_numbers=True, font_size=28, numbers_to_exclude=[])
        top.move_to([0, TOP_Y, 0])
        bot = NumberLine(x_range=out_range, unit_size=U, color=MUTED, stroke_width=3,
                         include_numbers=True, font_size=28)
        bot.move_to([0, BOT_Y, 0])
        return top, bot

    def build(self):
        top, bot = self.make_lines([-0.5, 6.5, 1])
        lab_in = jp("入力 x", size=26, color=C_X).next_to(top, UP, buff=0.25).align_to(top, RIGHT)
        lab_out = tex(r"f(x)=x^2", color=ACCENT).scale(0.8).next_to(bot, DOWN, buff=0.55).align_to(bot, RIGHT)
        lab_out2 = jp("出力", size=26, color=ACCENT).next_to(lab_out, LEFT, buff=0.2)

        # ---------------------------------------------------------- line 0
        with self.line(0) as d:
            self.play(Create(top), Create(bot), FadeIn(lab_in), FadeIn(lab_out), FadeIn(lab_out2),
                      run_time=1.5)
            a, b = 0.8, 1.2
            seg_in = Line(top.n2p(a), top.n2p(b), color=ACCENT, stroke_width=12)
            seg_out = Line(bot.n2p(a * a), bot.n2p(b * b), color=ACCENT, stroke_width=12)
            br_in = BraceBetweenPoints(top.n2p(a), top.n2p(b), UP, color=ACCENT).shift(UP * 0.05)
            br_out = BraceBetweenPoints(bot.n2p(a * a), bot.n2p(b * b), UP, color=ACCENT).shift(UP * 0.05)
            h1 = tex(r"h", color=ACCENT).scale(0.8).next_to(br_in, UP, buff=0.08)
            h2 = tex(r"2h", color=ACCENT).scale(0.8).next_to(br_out, UP, buff=0.08)
            ar1 = DashedLine(top.n2p(a) + DOWN * 0.35, bot.n2p(a * a) + UP * 0.12, color=MUTED,
                             stroke_width=2).add_tip(tip_length=0.15)
            ar2 = DashedLine(top.n2p(b) + DOWN * 0.35, bot.n2p(b * b) + UP * 0.12, color=MUTED,
                             stroke_width=2).add_tip(tip_length=0.15)
            self.play(Create(seg_in), GrowFromCenter(br_in), FadeIn(h1), run_time=1.0)
            self.play(Create(ar1), Create(ar2), run_time=0.9)
            self.play(TransformFromCopy(seg_in, seg_out), GrowFromCenter(br_out), FadeIn(h2), run_time=1.2)
            ratio = VGroup(jp("伸び率", size=34, color=ACCENT),
                           tex(r"=\frac{2h}{h}=2", color=ACCENT).scale(0.9)).arrange(RIGHT, buff=0.2)
            ratio.move_to([3.6, 0.35, 0])
            rbox = panel(ratio, buff=0.22, stroke=ACCENT)
            self.play(FadeIn(rbox), Write(ratio), run_time=1.2)
        zoom1 = VGroup(seg_in, seg_out, br_in, br_out, h1, h2, ar1, ar2, ratio, rbox)

        # ---------------------------------------------------------- line 1
        with self.line(1) as d:
            self.play(FadeOut(zoom1), run_time=0.6)
            deriv = VGroup(jp("伸び率", size=32, color=ACCENT), tex(r"(x^2)'=2x", color=ACCENT))
            deriv.arrange(RIGHT, buff=0.25).move_to([3.4, 0.4, 0])
            self.play(Write(deriv), run_time=1.0)

            xs = np.arange(-2.5, 2.51, 0.5)
            dots = VGroup(*[Dot(top.n2p(x), radius=0.08, color=xcol(x)) for x in xs])
            t = ValueTracker(0.0)

            def off(x):
                return 0.3 * min(1.0, max(0.0, -x / 0.35))

            def pos(x, tt):
                p0 = top.n2p(x)
                p1 = bot.n2p(x * x) + UP * off(x)
                return (1 - tt) * p0 + tt * p1

            def sheet():
                g = VGroup()
                tt = t.get_value()
                for lo, hi in ((-2.5, 0.0), (0.0, 2.5)):
                    s = np.linspace(lo, hi, 80)
                    for i in range(len(s) - 1):
                        g.add(Line(pos(s[i], tt), pos(s[i + 1], tt), stroke_width=7,
                                   color=xcol((s[i] + s[i + 1]) / 2)))
                return g

            band = always_redraw(sheet)
            for dt_, x in zip(dots, xs):
                dt_.add_updater(lambda m, x=x: m.move_to(pos(x, t.get_value())))
            self.play(FadeIn(band), LaggedStart(*[GrowFromCenter(dd) for dd in dots], lag_ratio=0.05),
                      run_time=1.0)
            self.add(dots)
            self.play(t.animate.set_value(1.0), run_time=4.0, rate_func=smooth)
            fold = Dot(bot.n2p(0) + UP * 0.05, radius=0.14, color=C_BAD)
            fold_ring = Circle(radius=0.32, color=C_BAD, stroke_width=4).move_to(fold)
            fold_lab = VGroup(jp("折り返し", size=28, color=C_BAD), jp("伸び率 = 0", size=28, color=C_BAD)) \
                .arrange(DOWN, buff=0.1).next_to(fold_ring, UP, buff=0.25)
            self.play(FadeIn(fold, scale=2), Create(fold_ring), FadeIn(fold_lab, shift=DOWN * 0.2), run_time=1.0)

        # ---------------------------------------------------------- line 2
        with self.line(2) as d:
            i_m, i_p = list(xs).index(-2.0), list(xs).index(2.0)
            dm, dp = dots[i_m], dots[i_p]
            for dd in dots:
                dd.clear_updaters()
            src_m = Dot(top.n2p(-2), radius=0.12, color=C_Y)
            src_p = Dot(top.n2p(2), radius=0.12, color=C_X)
            am = CurvedArrow(top.n2p(-2) + DOWN * 0.4, bot.n2p(4) + UP * 0.55 + LEFT * 0.1, angle=0.5,
                             color=C_Y, stroke_width=4, tip_length=0.2)
            ap = CurvedArrow(top.n2p(2) + DOWN * 0.4, bot.n2p(4) + UP * 0.55 + RIGHT * 0.1, angle=-0.4,
                             color=C_X, stroke_width=4, tip_length=0.2)
            self.play(FadeIn(src_m, scale=1.5), FadeIn(src_p, scale=1.5),
                      dm.animate.scale(1.6), dp.animate.scale(1.6), FadeOut(deriv), run_time=0.7)
            self.play(Create(am), Create(ap), run_time=1.4)
            same = jp("同じ場所！", size=34, color=C_BAD).move_to(bot.n2p(5.4) + UP * 0.8)
            hit = Circle(radius=0.35, color=C_BAD, stroke_width=4).move_to(bot.n2p(4) + UP * 0.15)
            self.play(Create(hit), FadeIn(same, shift=UP * 0.2), run_time=0.8)
            self.play(Indicate(hit, color=C_BAD, scale_factor=1.3), run_time=0.9)

        # ---------------------------------------------------------- line 3
        with self.line(3) as d:
            band.clear_updaters()
            self.play(*[FadeOut(m) for m in (band, dots, fold, fold_ring, fold_lab, src_m, src_p, am, ap,
                                             same, hit, top, bot, lab_in, lab_out, lab_out2)], run_time=0.8)
            q = VGroup(jp("伸び率がどこでも同じ", size=40),
                       tex(r"f'(x) = a \;\;(\neq 0)", color=ACCENT).scale(1.3)).arrange(DOWN, buff=0.45)
            q.move_to([0, 0.6, 0])
            self.play(FadeIn(q[0], shift=UP * 0.2), run_time=0.8)
            self.play(Write(q[1]), run_time=1.2)

        # ---------------------------------------------------------- line 4
        with self.line(4) as d:
            top2, bot2 = self.make_lines([-2.5, 4.5, 1])
            lin = tex(r"f(x)=2x+1", color=ACCENT).scale(0.9)
            lin.move_to([0.6, 0.35, 0])
            self.play(q.animate.scale(0.55).move_to([-4.4, 0.35, 0]), run_time=0.8)
            self.play(Create(top2), Create(bot2), Write(lin), run_time=1.0)
            segs = np.arange(-1.5, 1.5, 0.5)
            cols = [xcol(s + 0.25, -1.5, 1.5) for s in segs]
            sin = VGroup(*[Line(top2.n2p(s), top2.n2p(s + 0.5), stroke_width=12, color=c)
                           for s, c in zip(segs, cols)])
            sout = VGroup(*[Line(bot2.n2p(2 * s + 1), bot2.n2p(2 * s + 2), stroke_width=12, color=c)
                            for s, c in zip(segs, cols)])
            # small gaps between segments so each piece is visible
            for g in (sin, sout):
                for l in g:
                    l.scale(0.92)
            self.play(LaggedStart(*[Create(l) for l in sin], lag_ratio=0.15), run_time=0.9)
            self.play(LaggedStart(*[TransformFromCopy(a, b) for a, b in zip(sin, sout)], lag_ratio=0.12),
                      run_time=1.8)
            x2 = VGroup(*[tex(r"\times 2", color=INK).scale(0.6).next_to(l, UP, buff=0.12) for l in sout])
            self.play(LaggedStart(*[FadeIn(m, shift=DOWN * 0.1) for m in x2], lag_ratio=0.08), run_time=0.8)
            back = CurvedArrow(bot2.n2p(4.6) + RIGHT * 0.15 + UP * 0.1, top2.n2p(3.0) + RIGHT * 0.5 + DOWN * 0.1,
                               angle=1.0, color=C_GOOD, stroke_width=5, tip_length=0.22)
            ok = VGroup(jp("元に戻せる", size=32, color=C_GOOD),
                        tex(r"x=\frac{y-1}{2}", color=C_GOOD).scale(0.8)).arrange(DOWN, buff=0.15)
            ok.move_to([3.9, 0.35, 0])
            self.play(Create(back), FadeIn(ok, shift=UP * 0.2), run_time=1.2)

        # ---------------------------------------------------------- line 5
        with self.line(5) as d:
            self.play(*[FadeOut(m) for m in (top2, bot2, lin, sin, sout, x2, back, ok, q)], run_time=0.6)
            card_t = VGroup(jp("1次元： かんたん", size=52), Tex(r"\checkmark", color=C_GOOD).scale(2.4))
            card_t.arrange(RIGHT, buff=0.4).move_to([0, 0.5, 0])
            card = panel(card_t, buff=0.45, stroke=C_GOOD)
            self.play(FadeIn(card, scale=0.9), FadeIn(card_t[0]), run_time=0.6)
            self.play(Write(card_t[1]), run_time=0.5)
        self.play(FadeOut(card), FadeOut(card_t), run_time=0.5)

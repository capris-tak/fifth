import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *


def sheet_icon(width=2.4):
    p = grid_plane(x_range=(-2, 2, 0.5), y_range=(-2, 2, 0.5))
    p.scale_to_fit_width(width)
    p.prepare_for_nonlinear_transform()
    frame = Square(side_length=width, stroke_color=MUTED, stroke_width=2)
    return VGroup(p, frame)


def warp_fn(center, s):
    # shear-like polynomial bend (x, y + x^2) scaled to icon size, centred at `center`
    def f(pt):
        x, y = (pt[0] - center[0]) / s, (pt[1] - center[1]) / s
        return np.array([center[0] + s * (x + 0.12 * y * y), center[1] + s * (y + 0.28 * x * x - 0.5), 0])
    return f


class S07Necessary(NarratedScene):
    SCENE_ID = "s07_necessary"
    CHAPTER = "第6章"

    def build(self):
        W = 2.4
        s = W / 4
        y0 = 1.3
        # ---------------- line 0: F has a polynomial inverse G
        with self.line(0) as d:
            a = sheet_icon(W).move_to([-4.6, y0, 0])
            b = sheet_icon(W).move_to([0, y0, 0])
            c = sheet_icon(W).move_to([4.6, y0, 0])
            arrF = Arrow([-3.2, y0, 0], [-1.4, y0, 0], color=C_X, buff=0, stroke_width=6)
            lblF = tex("F", color=C_X).scale(1.1).next_to(arrF, UP, buff=0.12)
            lab_a = jp("元のシート", size=24, color=MUTED).next_to(a, DOWN, buff=0.2)
            lab_b = jp("変形後", size=24, color=MUTED).next_to(b, DOWN, buff=0.2)
            self.play(FadeIn(a, shift=UP * 0.2), FadeIn(lab_a), run_time=1.0)
            self.play(GrowArrow(arrF), Write(lblF), run_time=0.8)
            b_start = a.copy()
            self.play(b_start.animate.move_to(b), run_time=0.8)
            f = warp_fn(b.get_center(), s)
            self.play(ApplyPointwiseFunction(f, b_start[0]), FadeIn(lab_b), run_time=1.6)
            b = b_start
            tagF = jp("多項式", size=22, color=C_X).next_to(lblF, UP, buff=0.08)
            self.play(FadeIn(tagF), run_time=0.5)

        # ---------------- line 1: G∘F = id, so jacobians multiply to 1
        with self.line(1) as d:
            arrG = Arrow([1.4, y0, 0], [3.2, y0, 0], color=C_Y, buff=0, stroke_width=6)
            lblG = tex("G", color=C_Y).scale(1.1).next_to(arrG, UP, buff=0.12)
            tagG = jp("多項式", size=22, color=C_Y).next_to(lblG, UP, buff=0.08)
            lab_c = jp("元どおり！", size=24, color=C_GOOD).next_to(c, DOWN, buff=0.2)
            self.play(GrowArrow(arrG), Write(lblG), FadeIn(tagG), run_time=0.8)
            c_start = b.copy()
            self.play(c_start.animate.move_to(c), run_time=0.7)
            self.play(Transform(c_start, c), FadeIn(lab_c), run_time=1.2)
            idtxt = VGroup(tex(r"G\circ F", color=ACCENT).scale(1.0),
                           tex("="), jp("何もしない（恒等写像）", size=30, color=ACCENT)).arrange(RIGHT, buff=0.25)
            idtxt.move_to([0, -0.55, 0])
            self.play(FadeIn(idtxt, shift=UP * 0.2), run_time=0.8)
            self.wait(1.4)
            eq = tex(r"\det J_F(x,y)", r"\cdot", r"\det J_G\big(F(x,y)\big)", r"=", r"1").scale(1.15)
            eq[0].set_color(C_X); eq[2].set_color(C_Y); eq[4].set_color(ACCENT)
            eq.move_to([0, -1.45, 0])
            sub = jp("伸び率 × 伸び率", size=24, color=MUTED).next_to(eq, UP, buff=0.12)
            self.play(FadeOut(idtxt), Write(eq), run_time=1.4)
        top = VGroup(a, b, c_start, arrF, arrG, lblF, lblG, tagF, tagG, lab_a, lab_b, lab_c)

        # ---------------- line 2: polynomial x polynomial = 1 ?
        with self.line(2) as d:
            self.play(FadeOut(top), eq.animate.move_to([0, 2.5, 0]).scale(0.85), run_time=0.9)
            simp = VGroup(jp("（多項式）", size=40, color=C_X), tex(r"\times").scale(1.3),
                          jp("（多項式）", size=40, color=C_Y), tex("=").scale(1.3),
                          tex("1", color=ACCENT).scale(1.5)).arrange(RIGHT, buff=0.3)
            simp.move_to([0, 1.2, 0])
            q = jp("？", size=60, color=ACCENT).next_to(simp, RIGHT, buff=0.3)
            self.play(TransformFromCopy(eq, simp), run_time=1.0)
            self.play(FadeIn(q, scale=1.5), run_time=0.4)

        # ---------------- line 3: an x always survives
        with self.line(3) as d:
            ex = tex(r"(", r"x", r"+1)", r"(", r"x", r"-1)", r"=", r"x^2", r"-1").scale(1.3)
            ex.move_to([-0.6, -0.4, 0])
            for k in (1, 4):
                ex[k].set_color(C_X)
            self.play(Write(ex), run_time=1.4)
            neq = tex(r"\neq 1", color=C_BAD).scale(1.3).next_to(ex, RIGHT, buff=0.3)
            box = SurroundingRectangle(ex[7], color=C_BAD, buff=0.1)
            remain = jp("x が残る", size=30, color=C_BAD).next_to(box, DOWN, buff=0.25)
            self.play(Create(box), FadeIn(remain, shift=UP * 0.2), run_time=0.8)
            self.play(Write(neq), Indicate(ex[7], color=C_BAD), run_time=1.0)
            note = jp("x の次数は 掛けても消えない", size=26, color=MUTED).move_to([0, -1.8, 0])
            self.play(FadeIn(note), run_time=0.5)

        # ---------------- line 4: both are nonzero constants
        with self.line(4) as d:
            self.play(FadeOut(VGroup(ex, neq, box, remain, note)), run_time=0.6)
            concl = VGroup(tex(r"\det J_F", color=C_X).scale(1.2), tex(",").scale(1.2),
                           tex(r"\det J_G", color=C_Y).scale(1.2), jp("は どちらも", size=34),
                           jp("0でない定数", size=44, color=ACCENT)).arrange(RIGHT, buff=0.25)
            concl.move_to([0, -0.5, 0])
            cb = SurroundingRectangle(concl, color=ACCENT, buff=0.25, corner_radius=0.12)
            self.play(FadeIn(concl, shift=UP * 0.2), run_time=0.9)
            self.play(Create(cb), run_time=0.7)
            exs = tex(r"\text{e.g. }\ 2 \times \tfrac12 = 1", color=MUTED).scale(0.9).next_to(cb, DOWN, buff=0.3)
            self.play(FadeIn(exs), run_time=0.5)

        # ---------------- line 5: theorem statement + proven stamp
        with self.line(5) as d:
            self.play(FadeOut(VGroup(eq, simp, q, concl, cb, exs)), run_time=0.7)
            left = jp("元に戻せる", size=54, color=C_GOOD)
            imp = tex(r"\Longrightarrow").scale(1.8)
            right = VGroup(jp("ヤコビアンは", size=44),
                           jp("0でない定数", size=54, color=ACCENT)).arrange(DOWN, buff=0.15)
            stmt = VGroup(left, imp, right).arrange(RIGHT, buff=0.5).move_to([0, 0.8, 0])
            bg = panel(stmt, buff=0.45)
            self.play(FadeIn(bg), Write(left), run_time=1.0)
            self.play(GrowFromCenter(imp), run_time=0.5)
            self.play(FadeIn(right, shift=LEFT * 0.3), run_time=0.8)
            stamp_t = jp("証明済み ✓", size=40, color=C_GOOD, weight=BOLD)
            stamp_b = RoundedRectangle(corner_radius=0.12, width=stamp_t.width + 0.5, height=stamp_t.height + 0.35,
                                       stroke_color=C_GOOD, stroke_width=5)
            stamp = VGroup(stamp_b, stamp_t.move_to(stamp_b)).rotate(-10 * DEGREES).move_to([3.6, -1.35, 0])
            self.play(FadeIn(stamp, scale=2.2), run_time=0.5)
            self.play(Circumscribe(stamp, color=C_GOOD), run_time=0.8)
            self.wait(max(0.1, d - 5.2))
            self.play(FadeOut(VGroup(bg, stmt, stamp)), run_time=0.7)

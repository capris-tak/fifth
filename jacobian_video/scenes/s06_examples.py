import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *


def bent(m, n=20):
    m.insert_n_curves(n)
    return m


class S06Examples(NarratedScene):
    SCENE_ID = "s06_examples"
    CHAPTER = "第5章"

    def build(self):
        # ================================================= F(x, y) = (x, y + x^2)
        U = 0.85
        O = np.array([-3.4, -0.25, 0])     # screen position of math origin

        def s2m(p):
            return (p[0] - O[0]) / U, (p[1] - O[1]) / U

        def m2s(x, y):
            return O + np.array([x * U, y * U, 0])

        def Fwarp(p):
            x, y = s2m(p)
            return m2s(x, y + x * x)

        plane = grid_plane(x_range=(-1.5, 1.5, 0.5), y_range=(-2, 1.5, 0.5), x_length=3 * U, y_length=3.5 * U,
                           axis_config={"stroke_color": MUTED, "stroke_width": 2})
        plane.shift(m2s(0, 0) - plane.c2p(0, 0))
        plane.prepare_for_nonlinear_transform()
        Ftex = tex(r"F(x,y) = (", r"x", r",\ ", r"y + x^2", r")").scale(1.05)
        Ftex[1].set_color(C_X); Ftex[3].set_color(C_Y)
        Ftex.move_to([3.2, 2.75, 0])
        with self.line(0) as dur:
            self.play(Write(Ftex), Create(plane), run_time=1.6)
            self.play(ApplyPointwiseFunction(Fwarp, plane), run_time=min(3.5, dur - 1.8))

        # ---- line 1: Jacobian matrix step by step, det = 1
        m1 = tex(r"J_F = \begin{pmatrix} \partial_x P & \partial_y P \\ \partial_x Q & \partial_y Q \end{pmatrix}")
        m2 = tex(r"J_F = \begin{pmatrix} 1 & 0 \\ 2x & 1 \end{pmatrix}")
        for m in (m1, m2):
            m.scale(0.95).move_to([3.2, 1.35, 0])
        # colour entries of m2: column 1 (x-derivatives) blue, column 2 pink
        # glyph order: J _ F = ( 1 0 2 x 1 )
        m2[0][4].set_color(C_X); m2[0][6:8].set_color(C_X)
        m2[0][5].set_color(C_Y); m2[0][8].set_color(C_Y)
        PQ = tex(r"P = x,\quad Q = y + x^2", color=MUTED).scale(0.75).next_to(m1, DOWN, buff=0.2)
        d1 = tex(r"\det J_F", "=", r"1\cdot 1", "-", r"0\cdot 2x").move_to([3.2, -0.3, 0])
        d2 = tex(r"\det J_F", "=", "1").move_to([3.2, -0.3, 0])
        box = SurroundingRectangle(d2, color=C_GOOD, buff=0.2, corner_radius=0.1)
        with self.line(1) as dur:
            self.play(FadeIn(m1, shift=UP * 0.2), FadeIn(PQ), run_time=1.2)
            self.wait(0.8)
            self.play(TransformMatchingShapes(m1, m2), run_time=1.6)
            self.wait(1.4)
            self.play(Write(d1), run_time=1.6)
            self.wait(1.2)
            self.play(TransformMatchingTex(d1, d2), run_time=1.2)
            self.play(d2.animate.set_color(C_GOOD), Create(box), run_time=0.8)

        # ---- line 2: everywhere 1 -> area unchanged
        cells = VGroup()
        labels = VGroup()
        s = 0.5
        for (x0, y0) in [(-1.5, -0.5), (-0.5, -1.5), (0.5, -1.0), (1.0, 0.0), (-1.0, 0.5)]:
            pts = []
            for t in np.linspace(0, 1, 12):
                pts.append((x0 + s * t, y0))
            for t in np.linspace(0, 1, 6)[1:]:
                pts.append((x0 + s, y0 + s * t))
            for t in np.linspace(1, 0, 12)[1:]:
                pts.append((x0 + s * t, y0 + s))
            for t in np.linspace(1, 0, 6)[1:-1]:
                pts.append((x0, y0 + s * t))
            poly = Polygon(*[m2s(x, y + x * x) for (x, y) in pts], stroke_color=C_GOOD, stroke_width=3,
                           fill_color=C_GOOD, fill_opacity=0.45)
            cells.add(poly)
            labels.add(tex(r"\times 1", color=INK).scale(0.6).move_to(poly.get_center()))
        everywhere = jp("どこでも 面積 ×1", size=34, color=C_GOOD).move_to([3.2, -1.5, 0])
        with self.line(2) as dur:
            self.play(LaggedStart(*[FadeIn(c) for c in cells], lag_ratio=0.15), FadeIn(labels),
                      FadeIn(everywhere, shift=UP * 0.1), run_time=1.6)
            self.play(Indicate(box, color=C_GOOD), run_time=0.8)

        # ================================================= G(x, y) = (x^2, y)  (fold)
        V = 1.15
        Q0 = np.array([-3.0, 0.35, 0])
        XR, YR = 1.5, 1.5
        C = XR  # fold drawn as x -> x^2 / C so the picture stays the same width

        def g2s(x, y):
            return Q0 + np.array([x * V, y * V, 0])

        def fold_h(x, y, z, t):
            u, v = (x - Q0[0]) / V, (y - Q0[1]) / V
            nu = (1 - t) * u + t * u * u / C
            return np.array([Q0[0] + nu * V, y, z])

        def half(x_lo, x_hi, col):
            rect = Polygon(g2s(x_lo, -YR), g2s(x_hi, -YR), g2s(x_hi, YR), g2s(x_lo, YR),
                           stroke_width=0, fill_color=col, fill_opacity=0.35)
            bent(rect, 30)
            lines = VGroup()
            for xx in np.arange(x_lo, x_hi + 1e-9, 0.5):
                lines.add(Line(g2s(xx, -YR), g2s(xx, YR), stroke_color=col, stroke_width=2.5))
            for yy in np.arange(-YR, YR + 1e-9, 0.5):
                lines.add(bent(Line(g2s(x_lo, yy), g2s(x_hi, yy), stroke_color=col, stroke_width=2.5), 24))
            return VGroup(rect, lines)

        left = half(-XR, 0, C_BAD)
        right = half(0, XR, C_X)
        zero_line = Line(g2s(0, -YR - 0.2), g2s(0, YR + 0.2), stroke_color=C_BAD, stroke_width=7)
        zl_lbl = tex(r"x = 0", color=C_BAD).scale(0.8).next_to(zero_line, UP, buff=0.08)

        Gtex = tex(r"G(x,y) = (", r"x^2", r",\ ", r"y", r")").scale(1.05)
        Gtex[1].set_color(C_X); Gtex[3].set_color(C_Y)
        Gtex.move_to([3.2, 2.75, 0])
        gm = tex(r"J_G = \begin{pmatrix} 2x & 0 \\ 0 & 1 \end{pmatrix}").scale(0.95).move_to([3.2, 1.35, 0])
        gd = tex(r"\det J_G", "=", "2x").move_to([3.2, -0.1, 0])
        gd[2].set_color(ACCENT)
        zero_note = VGroup(tex(r"x = 0", color=C_BAD).scale(0.9), jp("で ゼロ", size=32, color=C_BAD)) \
            .arrange(RIGHT, buff=0.15).move_to([3.2, -1.1, 0])
        with self.line(3) as dur:
            fcontent = VGroup(plane, Ftex, m2, PQ, d2, box, cells, labels, everywhere)
            self.play(FadeOut(fcontent), run_time=0.8)
            self.play(Write(Gtex), FadeIn(left), FadeIn(right), run_time=1.4)
            self.play(FadeIn(gm, shift=UP * 0.2), run_time=1.0)
            self.play(Write(gd), run_time=1.2)
            self.wait(0.8)
            self.play(Create(zero_line), FadeIn(zl_lbl), FadeIn(zero_note, shift=UP * 0.1), run_time=1.2)
            self.play(Indicate(gd[2], color=C_BAD), run_time=1.0)

        # ---- line 4: fold, points overlap
        yd = 0.8
        dl = Dot(g2s(-1, yd), radius=0.11, color=ACCENT).set_stroke(BG, 2)
        dr = Dot(g2s(1, yd), radius=0.11, color=WHITE).set_stroke(BG, 2)
        lab_l = tex(r"(-1,\,y)", color=ACCENT).scale(0.6).next_to(dl, UP, buff=0.1)
        lab_r = tex(r"(1,\,y)", color=INK).scale(0.6).next_to(dr, UP, buff=0.1)
        sheet = VGroup(left, right)

        def mover(dot, u):
            start = g2s(u, yd)
            return UpdateFromAlphaFunc(dot, lambda m, a: m.move_to(fold_h(*start, a)))
        end_note = VGroup(jp("重なる", size=40, color=C_BAD), tex(r"\Rightarrow", color=INK),
                          jp("元に戻せない", size=40, color=C_BAD)).arrange(RIGHT, buff=0.2)
        end_note.move_to([0.2, -1.75, 0])
        with self.line(4) as dur:
            self.play(FadeIn(dl), FadeIn(dr), FadeIn(lab_l), FadeIn(lab_r), FadeOut(zl_lbl), run_time=0.7)
            self.play(FadeOut(lab_l), FadeOut(lab_r), run_time=0.3)
            self.play(Homotopy(fold_h, sheet), mover(dl, -1), mover(dr, 1), zero_line.animate.set_stroke(opacity=0.5),
                      run_time=2.6, rate_func=smooth)
            ring = Circle(radius=0.28, color=C_BAD, stroke_width=5).move_to(dr)
            self.play(Create(ring), Flash(dr.get_center(), color=C_BAD), FadeIn(end_note, shift=UP * 0.15),
                      run_time=1.0)
            self.wait(max(0.1, dur - 4.9))
            self.play(FadeOut(VGroup(sheet, dl, dr, ring, zero_line, Gtex, gm, gd, zero_note, end_note)), run_time=0.6)

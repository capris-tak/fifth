import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *

S = 0.95                      # screen units per math unit for the rubber sheet
O = np.array([-1.95, -0.8, 0])  # screen position of the math origin
K = 0.3                       # visual scale of the x^2 shift (true formula shown on screen)
XR, YR = 3.0, 1.5


def to_m(p):
    return (p[0] - O[0]) / S, (p[1] - O[1]) / S


def to_s(x, y):
    return O + np.array([x * S, y * S, 0])


def fwd(p):
    x, y = to_m(p)
    return to_s(x, y + K * x * x)


def inv(p):
    x, y = to_m(p)
    return to_s(x, y - K * x * x)


def wobble(p):
    x, y = to_m(p)
    return to_s(x + 0.15 * np.sin(1.8 * y), y + 0.15 * np.sin(1.6 * x))


def cx(*parts, **kw):
    """MathTex with x / P in C_X and y / Q in C_Y."""
    m = MathTex(*parts, color=INK, **kw)
    m.set_color_by_tex_to_color_map({"x": C_X, "P": C_X, "y": C_Y, "Q": C_Y})
    return m


class S04TwoVar(NarratedScene):
    SCENE_ID = "s04_two_var"
    CHAPTER = "第3章"

    def rubber_sheet(self):
        g = VGroup()
        for x in np.arange(-XR, XR + 1e-6, 0.5):
            main = abs(x) < 1e-6 or abs(abs(x) - XR) < 1e-6
            l = Line(to_s(x, -YR), to_s(x, YR), stroke_width=4 if main else 2.5,
                     color=INK if abs(x) < 1e-6 else C_X, stroke_opacity=1 if main else 0.75)
            l.insert_n_curves(40)
            g.add(l)
        for y in np.arange(-YR, YR + 1e-6, 0.5):
            main = abs(y) < 1e-6 or abs(abs(y) - YR) < 1e-6
            l = Line(to_s(-XR, y), to_s(XR, y), stroke_width=4 if main else 2.5,
                     color=INK if abs(y) < 1e-6 else C_Y, stroke_opacity=1 if main else 0.75)
            l.insert_n_curves(80)
            g.add(l)
        fill = Rectangle(width=2 * XR * S, height=2 * YR * S, fill_color=C_GRID, fill_opacity=0.12,
                         stroke_width=0).move_to(to_s(0, 0))
        return fill, g

    def smiley(self, c=(1.7, -0.35), r=0.6):
        c = np.array(c)
        face = Circle(radius=r * S, color=ACCENT, stroke_width=5).move_to(to_s(*c))
        face.insert_n_curves(30)
        eyes = VGroup(*[Circle(radius=0.08 * S, fill_color=ACCENT, fill_opacity=1, stroke_width=0)
                        .move_to(to_s(c[0] + dx, c[1] + 0.18)) for dx in (-0.2, 0.2)])
        mouth = Arc(radius=0.33 * S, start_angle=-PI * 0.85, angle=PI * 0.7, color=ACCENT, stroke_width=5)
        mouth.move_arc_center_to(to_s(c[0], c[1] + 0.05))
        mouth.insert_n_curves(20)
        return VGroup(face, eyes, mouth)

    def build(self):
        # ---------------------------------------------------------- line 0
        with self.line(0) as d:
            axl = Axes(x_range=[-0.5, 3, 1], y_range=[-0.5, 2.5, 1], x_length=3.4, y_length=2.6,
                       axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False})
            axr = axl.copy()
            axl.move_to([-3.4, 1.45, 0])
            axr.move_to([3.4, 1.45, 0])
            pl = axl.c2p(1.2, 1.0)
            pr = axr.c2p(2.3, 1.9)
            dl = Dot(pl, radius=0.11, color=ACCENT)
            dr = Dot(pr, radius=0.11, color=ACCENT)
            ll = cx(r"(", r"x", r",\,", r"y", r")").scale(0.9).next_to(dl, UR, buff=0.08)
            lr = cx(r"(", r"P", r",\,", r"Q", r")").scale(0.9).next_to(dr, RIGHT, buff=0.12)
            arr = CurvedArrow(axl.get_right() + UP * 0.6 + LEFT * 0.2, axr.get_left() + UP * 0.6 + RIGHT * 0.2,
                              angle=-0.5, color=ACCENT, stroke_width=5, tip_length=0.25)
            flab = tex(r"F", color=ACCENT).next_to(arr, UP, buff=0.1)
            mapsto = cx(r"(", r"x", r",\,", r"y", r")", r"\;\longmapsto\;", r"(", r"P", r",\,", r"Q", r")")
            mapsto.scale(1.2).move_to([0, -0.55, 0])
            self.play(Create(axl), Create(axr), run_time=1.0)
            self.play(FadeIn(dl, scale=2), Write(ll), run_time=0.9)
            self.play(Create(arr), FadeIn(flab), TransformFromCopy(dl, dr), run_time=1.5)
            self.play(Write(lr), run_time=0.7)
            self.play(Write(mapsto), run_time=1.2)

        # ---------------------------------------------------------- line 1
        with self.line(1) as d:
            pq = VGroup(cx(r"P", r"=", r"x", r"+", r"y", r"^2"),
                        cx(r"Q", r"=", r"3", r"x", r"y", r"-", r"1")).arrange(RIGHT, buff=1.4)
            pq.scale(1.2).move_to([0, -0.55, 0])
            self.play(FadeOut(mapsto, shift=UP * 0.2), FadeIn(pq, shift=UP * 0.2), run_time=1.0)
            cap = VGroup(jp("多項式", size=34, color=ACCENT), jp("＝ 足し算と掛け算だけ", size=32))
            cap.arrange(RIGHT, buff=0.3).move_to([0, -1.65, 0])
            self.play(FadeIn(cap, shift=UP * 0.15), run_time=0.8)
            self.play(LaggedStart(*[Circumscribe(m, color=ACCENT, buff=0.06, fade_out=True) for m in
                                    (pq[0][3], pq[0][5], VGroup(pq[1][2], pq[1][3], pq[1][4]), pq[1][5])], lag_ratio=0.2),
                      run_time=2.2)
        intro = VGroup(axl, axr, dl, dr, ll, lr, arr, flab, pq, cap)

        # ---------------------------------------------------------- line 2
        with self.line(2) as d:
            self.play(FadeOut(intro), run_time=0.6)
            fill, grid = self.rubber_sheet()
            face = self.smiley()
            dots = VGroup(*[Dot(to_s(x, y), radius=0.1, color=c) for x, y, c in
                            ((-2.0, 0.5, C_GOOD), (-1.0, -1.0, ACCENT), (0.5, 1.0, C_GOOD), (-2.5, -0.5, ACCENT))])
            sheet = VGroup(fill, grid, face, dots)
            title = jp("方眼紙のゴムシート", size=36).move_to(to_s(0, YR) + UP * 0.7)
            self.play(FadeIn(fill), LaggedStart(*[Create(l) for l in grid], lag_ratio=0.03),
                      FadeIn(title, shift=DOWN * 0.2), run_time=1.6)
            self.play(Create(face), FadeIn(dots, scale=2), run_time=0.8)
            sheet.save_state()
            self.play(ApplyPointwiseFunction(wobble, sheet), run_time=1.3)
            self.play(Restore(sheet), run_time=1.2)

        # ---------------------------------------------------------- line 3
        with self.line(3) as d:
            fF = cx(r"F", r"(", r"x", r",\,", r"y", r")", r"=", r"(", r"x", r",\;", r"y", r"+", r"x", r"^2", r")")
            fF.set_color_by_tex("F", ACCENT)
            fF[0].set_color(ACCENT)
            fF.scale(0.95).move_to([4.15, 2.6, 0])
            sub = jp("縦方向に、場所ごとにずらす", size=26, color=MUTED).next_to(fF, DOWN, buff=0.3)
            self.play(FadeOut(title), Write(fF), run_time=1.4)
            self.play(FadeIn(sub, shift=UP * 0.1), run_time=0.6)
            ups = VGroup()
            for x in (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0):
                h = K * x * x
                ups.add(Arrow(to_s(x, YR), to_s(x, YR + h), buff=0, color=ACCENT, stroke_width=5,
                              max_tip_length_to_length_ratio=0.35, tip_length=0.2))
            self.play(LaggedStart(*[GrowArrow(a) for a in ups], lag_ratio=0.08), run_time=1.0)
            self.play(ApplyPointwiseFunction(fwd, sheet), run_time=3.6, rate_func=smooth)
            self.play(FadeOut(ups), run_time=0.5)

        # ---------------------------------------------------------- line 4
        with self.line(4) as d:
            chk = VGroup(*[VGroup(Tex(r"\checkmark", color=C_GOOD).scale(1.3), jp(t, size=32, color=C_GOOD))
                           .arrange(RIGHT, buff=0.25) for t in ("破れない", "重ならない")])
            chk.arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([4.15, 0.75, 0])
            self.play(LaggedStart(*[FadeIn(c, shift=RIGHT * 0.2) for c in chk], lag_ratio=0.4), run_time=1.3)
            self.play(Indicate(face, color=C_GOOD, scale_factor=1.1), run_time=1.2)

        # ---------------------------------------------------------- line 5
        with self.line(5) as d:
            fI = cx(r"F^{-1}", r"(", r"x", r",\,", r"y", r")", r"=", r"(", r"x", r",\;", r"y", r"-", r"x", r"^2",
                    r")")
            fI[0].set_color(C_GOOD)
            fI.scale(0.95).move_to([4.15, -0.55, 0])
            self.play(FadeOut(chk), Write(fI), run_time=1.3)
            self.play(ApplyPointwiseFunction(inv, sheet), run_time=3.0, rate_func=smooth)
            exact = jp("ぴったり元通り", size=30, color=C_GOOD).move_to(to_s(0, YR) + UP * 0.55)
            poly = jp("戻す式も多項式", size=30, color=ACCENT).next_to(fI, DOWN, buff=0.35)
            self.play(FadeIn(exact, shift=DOWN * 0.15), Circumscribe(fI, color=ACCENT), run_time=1.2)
            self.play(FadeIn(poly, shift=UP * 0.15), run_time=0.7)
        self.play(FadeOut(VGroup(sheet, fF, sub, fI, exact, poly)), run_time=0.6)

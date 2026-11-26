import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *


def F(x, y):
    return np.array([x + 0.3 * np.sin(x) + 0.3 * np.sin(y), y + 0.35 * np.sin(x)])


def JF(x, y):
    return np.array([[1 + 0.3 * np.cos(x), 0.3 * np.cos(y)],
                     [0.35 * np.cos(x), 1.0]])


P0 = np.array([0.6, 0.4])     # point we zoom into
H = 0.4                        # side of the "tiny" square (math units)
G_CENTER = np.array([3.2, 0.45, 0])
G_UNIT = 0.8
Z_CENTER = np.array([-3.4, 0.4, 0])
K = 2.2                        # zoom factor (screen units per math unit)
R = 0.6                        # half-size of zoomed region (math units)


def zoom_flat(q):
    return Z_CENTER + np.array([*(K * (np.asarray(q) - P0)), 0])


def zoom_def(q):
    return Z_CENTER + np.array([*(K * (F(*q) - F(*P0))), 0])


def zoom_warp(pt):
    q = P0 + (pt[:2] - Z_CENTER[:2]) / K
    return zoom_def(q)


def bent_line(a, b, n=24, **kw):
    l = Line(a, b, **kw)
    l.insert_n_curves(n)
    return l


class S05Jacobian(NarratedScene):
    SCENE_ID = "s05_jacobian"
    CHAPTER = "第4章"

    def build(self):
        Jm = JF(*P0)
        a, b, c, d = Jm[0, 0], Jm[0, 1], Jm[1, 0], Jm[1, 1]
        det = a * d - b * c

        # ------------------------------------------------ line 0: rubber sheet deforms
        plane = grid_plane(x_range=(-3, 3, 0.5), y_range=(-2.5, 2.5, 0.5), x_length=6 * G_UNIT,
                           y_length=5 * G_UNIT, axis_config={"stroke_color": MUTED, "stroke_width": 2})
        plane.move_to(G_CENTER)
        plane.prepare_for_nonlinear_transform()

        def gmap(pt):
            u, v = plane.p2c(pt)
            return plane.c2p(*F(u, v))

        q = jp("2次元の「伸び率」は？", size=44, color=ACCENT).move_to([-3.3, 1.2, 0])
        with self.line(0) as dur:
            self.play(Create(plane), FadeIn(q, shift=UP * 0.2), run_time=1.3)
            self.play(ApplyPointwiseFunction(gmap, plane), run_time=dur - 1.3)

        # ------------------------------------------------ line 1: zoom in
        sq_pts = [P0, P0 + [H, 0], P0 + [H, H], P0 + [0, H]]
        tiny = Polygon(*[plane.c2p(*F(*p)) for p in sq_pts], stroke_color=ACCENT, stroke_width=3,
                       fill_color=ACCENT, fill_opacity=0.5)
        window = Square(side_length=2 * R * G_UNIT * 1.35, stroke_color=ACCENT, stroke_width=3) \
            .move_to(plane.c2p(*F(*(P0 + H / 2))))
        frame = Square(side_length=4.3, stroke_color=ACCENT, stroke_width=3, fill_color=BG,
                       fill_opacity=1).move_to(Z_CENTER)
        # local (undeformed) fine grid inside the zoom
        loc = VGroup()
        ticks = np.arange(-R, R + 1e-9, 0.2)
        for t in ticks:
            loc.add(bent_line(zoom_flat(P0 + [t, -R]), zoom_flat(P0 + [t, R]), stroke_color=C_GRID, stroke_width=2))
            loc.add(bent_line(zoom_flat(P0 + [-R, t]), zoom_flat(P0 + [R, t]), stroke_color=C_GRID, stroke_width=2))
        zsq = Polygon(*[zoom_flat(p) for p in sq_pts], stroke_color=ACCENT, stroke_width=4,
                      fill_color=ACCENT, fill_opacity=0.35)
        zsq.insert_n_curves(16)
        zoom_lbl = jp("拡大", size=28, color=ACCENT).next_to(frame, UP, buff=0.08).align_to(frame, LEFT)
        with self.line(1) as dur:
            self.play(FadeOut(q), FadeIn(tiny), Create(window), run_time=1.0)
            self.play(TransformFromCopy(window, frame), FadeIn(zoom_lbl), run_time=1.2)
            self.play(Create(loc), FadeIn(zsq), run_time=dur - 2.2)

        # ------------------------------------------------ line 2: square -> parallelogram
        ref_sq = DashedVMobject(Polygon(*[zoom_flat(p) for p in sq_pts], stroke_color=MUTED, stroke_width=2),
                                num_dashes=24)
        o = zoom_def(P0)
        vx = np.array([a, c, 0]) * H * K
        vy = np.array([b, d, 0]) * H * K
        ax = Arrow(o, o + vx, buff=0, color=C_X, stroke_width=7, max_tip_length_to_length_ratio=0.22)
        ay = Arrow(o, o + vy, buff=0, color=C_Y, stroke_width=7, max_tip_length_to_length_ratio=0.22)
        lx = tex(r"x", color=C_X).scale(0.9).next_to(ax.get_end(), DR, buff=0.08)
        ly = tex(r"y", color=C_Y).scale(0.9).next_to(ay.get_end(), UL, buff=0.08)
        para_lbl = jp("ほぼ平行四辺形", size=26, color=INK).next_to(frame, DOWN, buff=0.1)
        with self.line(2) as dur:
            self.add(ref_sq)
            self.play(ApplyPointwiseFunction(zoom_warp, VGroup(loc, zsq)), run_time=2.5)
            self.play(GrowArrow(ax), GrowArrow(ay), FadeIn(lx), FadeIn(ly), run_time=1.2)
            self.play(FadeIn(para_lbl, shift=UP * 0.1), run_time=0.8)

        # ------------------------------------------------ line 3: Jacobian matrix
        ent = [[r"\dfrac{\partial P}{\partial x}", r"\dfrac{\partial P}{\partial y}"],
               [r"\dfrac{\partial Q}{\partial x}", r"\dfrac{\partial Q}{\partial y}"]]
        M = MobjectMatrix([[tex(e) for e in row] for row in ent], v_buff=1.55, h_buff=1.6,
                          bracket_config={"color": INK})
        M.get_columns()[0].set_color(C_X)
        M.get_columns()[1].set_color(C_Y)
        Jlbl = tex(r"J =").scale(1.1)
        Jgrp = VGroup(Jlbl, M).arrange(RIGHT, buff=0.25)
        Jgrp.scale_to_fit_height(2.45).move_to([3.3, 1.55, 0])
        Jname = jp("ヤコビ行列", size=32, color=ACCENT).next_to(Jgrp, UP, buff=0.1)
        Fdef = tex(r"F(x,y) = (P, Q)").scale(0.8).set_color(MUTED).next_to(Jgrp, DOWN, buff=0.2)
        with self.line(3) as dur:
            self.play(FadeOut(VGroup(plane, tiny, window)), run_time=0.8)
            self.play(FadeIn(Jname), Write(Jlbl), Create(M.get_brackets()), run_time=1.0)
            self.play(LaggedStart(*[FadeIn(e, scale=0.6) for e in M.get_entries()], lag_ratio=0.3),
                      FadeIn(Fdef), run_time=2.0)

        # ------------------------------------------------ line 4: partial derivatives
        tr = ValueTracker(0.0)
        mode = {"dir": np.array([1.0, 0.0])}
        dot = always_redraw(lambda: Dot(zoom_def(P0 + mode["dir"] * tr.get_value()), radius=0.09,
                                        color=WHITE))
        onlyx = jp("x だけ動かす", size=30, color=C_X).move_to([3.3, -1.0, 0])
        onlyy = jp("y だけ動かす", size=30, color=C_Y).move_to([3.3, -1.0, 0])
        bx = SurroundingRectangle(M.get_columns()[0], color=C_X, buff=0.12)
        by = SurroundingRectangle(M.get_columns()[1], color=C_Y, buff=0.12)
        with self.line(4) as dur:
            self.play(FadeOut(Fdef), FadeOut(para_lbl), run_time=0.4)
            self.add(dot)
            self.play(FadeIn(onlyx), Create(bx), run_time=0.6)
            self.play(tr.animate.set_value(H), run_time=1.4, rate_func=smooth)
            self.play(Indicate(ax, color=C_X, scale_factor=1.15), run_time=0.8)
            tr.set_value(0)
            mode["dir"] = np.array([0.0, 1.0])
            self.play(FadeOut(onlyx), FadeIn(onlyy), ReplacementTransform(bx, by), run_time=0.6)
            self.play(tr.animate.set_value(H), run_time=1.4, rate_func=smooth)
            self.play(Indicate(ay, color=C_Y, scale_factor=1.15), run_time=0.8)

        # ------------------------------------------------ line 5: determinant = area factor
        abcd = MobjectMatrix([[tex("a", color=C_X), tex("b", color=C_Y)],
                              [tex("c", color=C_X), tex("d", color=C_Y)]], v_buff=1.55, h_buff=1.6,
                             bracket_config={"color": INK})
        for e in abcd.get_entries():
            e.scale(1.25)
        abcd.stretch_to_fit_height(M.height).move_to(M)
        for e, src in zip(abcd.get_entries(), M.get_entries()):
            e.move_to(src)
        dline = tex(r"\det J", "=", "a", "d", "-", "b", "c").scale(1.2)
        dline[2].set_color(C_X); dline[3].set_color(C_Y); dline[5].set_color(C_Y); dline[6].set_color(C_X)
        para = Polygon(o, o + vx, o + vx + vy, o + vy, stroke_width=0, fill_color=ACCENT, fill_opacity=0.55)
        area_lbl = VGroup(jp("面積", size=26), tex(rf"\times {det:.2f}", color=ACCENT).scale(0.8)) \
            .arrange(RIGHT, buff=0.1)
        area_lbl.add_background_rectangle(color=BG, opacity=0.8, buff=0.06)
        area_lbl.next_to(frame, DOWN, buff=0.1)
        one_lbl = jp("点線 = 元の正方形（面積 1）", size=20, color=MUTED)
        one_lbl.next_to(frame.get_corner(UL), DR, buff=0.15)
        one_lbl.add_background_rectangle(color=BG, opacity=0.8, buff=0.05)
        rate = jp("＝ 面積の倍率", size=32, color=ACCENT).move_to([3.3, -0.95, 0])
        jac = VGroup(jp("ヤコビアン", size=36, color=ACCENT), tex(r"= \det J", color=ACCENT).scale(1.1)) \
            .arrange(RIGHT, buff=0.2).move_to([3.3, -1.78, 0])
        jbox = SurroundingRectangle(jac, color=ACCENT, buff=0.18, corner_radius=0.12)
        with self.line(5) as dur:
            self.play(FadeOut(onlyy), FadeOut(by), FadeOut(dot), run_time=0.4)
            self.play(*[ReplacementTransform(e, f) for e, f in zip(M.get_entries(), abcd.get_entries())],
                      run_time=1.2)
            self.wait(0.4)
            dline.move_to([3.3, -0.25, 0])
            self.play(Write(dline), run_time=1.6)
            self.play(FadeIn(para), FadeIn(one_lbl), run_time=1.0)
            self.play(Indicate(para, color=ACCENT, scale_factor=1.05), FadeIn(area_lbl), FadeIn(rate, shift=UP * 0.1),
                      run_time=1.4)
            self.wait(max(0.1, dur - 7.5))
            self.play(FadeIn(jac, shift=UP * 0.15), Create(jbox), run_time=1.0)

        # ------------------------------------------------ line 6: summary card
        card_t = VGroup(jp("ヤコビアン", size=56, color=ACCENT),
                        jp("＝ 2次元版の「伸び率」", size=50, color=INK)).arrange(DOWN, buff=0.35)
        card_t.move_to([0, 0.55, 0])
        card = panel(card_t, buff=0.5, stroke=ACCENT)
        with self.line(6) as dur:
            content = Group(*[m for m in self.mobjects if m not in (self.chrome, self._sub, getattr(self, "chip", None))
                               and m not in self.chars.values()])
            self.play(FadeOut(content), run_time=0.7)
            self.play(FadeIn(card, scale=0.9), FadeIn(card_t, scale=0.9), run_time=0.8)
        self.play(FadeOut(VGroup(card, card_t)), run_time=0.6)

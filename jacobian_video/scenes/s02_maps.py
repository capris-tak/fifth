import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *


def gear(r=0.32, teeth=8, color=MUTED):
    pts = []
    n = teeth * 4
    for k in range(n):
        a = TAU * k / n
        rr = r if (k % 4) in (0, 1) else r * 0.72
        pts.append([rr * np.cos(a), rr * np.sin(a), 0])
    g = Polygon(*pts, color=color, fill_color=color, fill_opacity=0.35, stroke_width=3)
    hole = Circle(radius=r * 0.25, color=color, stroke_width=3)
    return VGroup(g, hole)


def ball(label, color=C_X, r=0.42):
    c = Circle(radius=r, fill_color=color, fill_opacity=0.9, stroke_color=INK, stroke_width=2)
    t = tex(label, color=BG).scale(1.1).move_to(c)
    if t.width > 1.5 * r:
        t.scale_to_fit_width(1.5 * r)
    return VGroup(c, t)


class S02Maps(NarratedScene):
    SCENE_ID = "s02_maps"
    CHAPTER = "第1章"

    def build(self):
        Y = 0.9
        box = RoundedRectangle(corner_radius=0.3, width=3.4, height=2.3, fill_color=PANEL, fill_opacity=1,
                               stroke_color=ACCENT, stroke_width=4).move_to([0, Y, 0])
        inlet = Polygon([-1.7, Y + 0.5, 0], [-2.2, Y + 0.75, 0], [-2.2, Y - 0.75, 0], [-1.7, Y - 0.5, 0],
                        fill_color=PANEL, fill_opacity=1, stroke_color=ACCENT, stroke_width=3)
        outlet = inlet.copy().rotate(PI, about_point=box.get_center())
        g1 = gear(0.40).move_to(box.get_corner(UL) + np.array([0.5, -0.45, 0]))
        g2 = gear(0.30, 7).move_to(g1.get_center() + np.array([0.62, -0.18, 0]))
        g3 = gear(0.36).move_to(box.get_corner(UR) + np.array([-0.5, -0.45, 0]))
        gears = VGroup(g1, g2, g3)
        flabel = tex("f", color=ACCENT).scale(1.6).move_to(box.get_center() + DOWN * 0.35)
        machine = VGroup(inlet, outlet, box, gears, flabel)
        name = jp("変換マシン", size=44, color=ACCENT).next_to(box, UP, buff=0.4)
        in_lab = jp("入力", size=30, color=MUTED).move_to([-4.8, Y + 1.0, 0])
        out_lab = jp("出力", size=30, color=MUTED).move_to([4.8, Y + 1.0, 0])

        spin = ValueTracker(0)
        for g, s in ((g1, 1), (g2, -1.3), (g3, -1)):
            g.last = [0.0]

            def upd(m, s=s):
                a = spin.get_value() * s
                m.rotate(a - m.last[0])
                m.last[0] = a
            g.add_updater(upd)

        def run_machine(t=1.0):
            return spin.animate(run_time=t, rate_func=linear).increment_value(TAU * 0.8 * t)

        L, R = np.array([-4.8, Y, 0]), np.array([4.8, Y, 0])
        IN, OUT = np.array([-1.9, Y, 0]), np.array([1.9, Y, 0])

        # ---------- line 0: machine
        with self.line(0) as d:
            self.play(FadeIn(box, scale=0.8), FadeIn(inlet), FadeIn(outlet), run_time=0.8)
            self.play(Write(name), LaggedStart(*[GrowFromCenter(g) for g in gears], lag_ratio=0.2),
                      FadeIn(flabel), run_time=1.2)
            self.play(FadeIn(in_lab), FadeIn(out_lab), run_time=0.5)
            q = ball(r"?", MUTED).move_to(L)
            self.play(FadeIn(q, scale=0.5), run_time=0.4)
            self.play(q.animate.move_to(IN).scale(0.4).set_opacity(0), run_time=0.8)
            q2 = ball(r"?", ACCENT).move_to(OUT).scale(0.4).set_opacity(0)
            self.play(run_machine(1.0))
            self.play(q2.animate.move_to(R).scale(2.5).set_opacity(1), run_time=0.8)
            self.play(FadeOut(q2), run_time=0.4)
            self.remove(q)

        # ---------- line 1: f(x)=2x+1, 3 -> 7
        formula = tex(r"f(x) = 2x + 1", color=INK).scale(1.15).next_to(box, DOWN, buff=0.45)
        with self.line(1) as d:
            self.play(Write(formula), flabel.animate.scale(0.8).move_to(box.get_center() + DOWN * 0.45),
                      run_time=1.3)
            b3 = ball("3", C_X).move_to(L)
            self.play(FadeIn(b3, scale=0.5), run_time=0.5)
            calc = tex(r"2\cdot 3 + 1 = 7", color=MUTED).scale(0.9).next_to(formula, DOWN, buff=0.3)
            self.play(b3.animate.move_to(IN).scale(0.4).set_opacity(0), run_time=0.9)
            self.play(run_machine(1.2), Write(calc, run_time=1.2))
            b7 = ball("7", C_Y).move_to(OUT).scale(0.4).set_opacity(0)
            self.play(b7.animate.move_to(R).scale(2.5).set_opacity(1), run_time=0.9)
            b3s = ball("3", C_X).move_to(L)
            self.play(FadeIn(b3s), Indicate(b7, color=ACCENT), run_time=0.8)
            self.remove(b3)

        # ---------- line 2: reverse 7 -> 3
        with self.line(2) as d:
            back = CurvedArrow(R + UP * 0.55, L + UP * 0.55, angle=PI / 3.2, color=C_GOOD, stroke_width=7)
            self.play(FadeOut(in_lab), FadeOut(out_lab), FadeOut(name), run_time=0.4)
            self.play(Create(back), run_time=1.4)
            self.play(Indicate(b3s, color=C_GOOD, scale_factor=1.25), run_time=0.8)

        # ---------- line 3: inverse map
        with self.line(3) as d:
            inv_t = VGroup(jp("逆写像", size=40, color=C_GOOD), tex(r"f^{-1}", color=C_GOOD).scale(1.2)) \
                .arrange(RIGHT, buff=0.3).move_to(back.get_top() + UP * 0.35)
            inv_f = tex(r"f^{-1}(y) = \frac{y-1}{2}", color=C_GOOD).scale(0.9).next_to(b7, DOWN, buff=0.4)
            self.play(FadeIn(inv_t, shift=DOWN * 0.2), run_time=0.8)
            self.play(Circumscribe(inv_t, color=C_GOOD), run_time=1.0)
            self.play(FadeIn(inv_f, shift=DOWN * 0.2), run_time=0.8)
            ok = jp("元に戻せる", size=34, color=C_GOOD)
            ok_g = VGroup(Text("✔", font=JP_FONT, font_size=40, color=C_GOOD), ok).arrange(RIGHT, buff=0.15)
            ok_g.next_to(b3s, DOWN, buff=0.45)
            self.play(FadeIn(ok_g, scale=0.8), box.animate.set_stroke(C_GOOD), run_time=0.8)

        # ---------- line 4: f(x)=x^2, 2 and -2 -> 4
        formula2 = tex(r"f(x) = x^2", color=INK).scale(1.15).move_to(formula)
        with self.line(4) as d:
            self.play(FadeOut(VGroup(back, inv_t, inv_f, ok_g, b3s, b7, calc)),
                      box.animate.set_stroke(ACCENT), run_time=0.8)
            self.play(TransformMatchingTex(formula, formula2), run_time=1.0)
            bp = ball("2", C_X).move_to(L + UP * 0.9)
            bm = ball("-2", C_X).move_to(L + DOWN * 0.9)
            self.play(FadeIn(bp, scale=0.5), FadeIn(bm, scale=0.5), run_time=0.6)
            self.play(bp.animate.move_to(IN).scale(0.4).set_opacity(0), run_time=0.8)
            self.play(run_machine(0.7))
            o1 = ball("4", C_Y).move_to(OUT).scale(0.4).set_opacity(0)
            self.play(o1.animate.move_to(R + UP * 0.9).scale(2.5).set_opacity(1), run_time=0.7)
            self.play(bm.animate.move_to(IN).scale(0.4).set_opacity(0), run_time=0.8)
            self.play(run_machine(0.7))
            o2 = ball("4", C_Y).move_to(OUT).scale(0.4).set_opacity(0)
            self.play(o2.animate.move_to(R + DOWN * 0.9).scale(2.5).set_opacity(1), run_time=0.7)
            self.play(o1.animate.move_to(R), o2.animate.move_to(R), run_time=0.6)
            self.remove(o2)
            # show the inputs again as ghosts for the next line
            gp = ball("2", C_X).move_to(L + UP * 0.9)
            gm = ball("-2", C_X).move_to(L + DOWN * 0.9)
            sq = tex(r"2^2 = (-2)^2 = 4", color=MUTED).scale(0.9).next_to(formula2, DOWN, buff=0.3)
            self.play(Flash(o1, color=ACCENT), FadeIn(gp), FadeIn(gm), Write(sq), run_time=0.8)
            self.remove(bp, bm)

        # ---------- line 5: can't go back
        with self.line(5) as d:
            a1 = CurvedArrow(R + UP * 0.5, L + UP * 1.35, angle=PI / 4, color=C_BAD, stroke_width=6)
            a2 = CurvedArrow(R + DOWN * 0.5, L + DOWN * 1.35, angle=-PI / 4, color=C_BAD, stroke_width=6)
            a1 = DashedVMobject(a1, num_dashes=30)
            a2 = DashedVMobject(a2, num_dashes=30)
            qm1 = jp("？", size=52, color=C_BAD).move_to([0, Y + 2.0, 0])
            qm2 = jp("？", size=52, color=C_BAD).move_to([0, Y - 1.95, 0])
            qm1 = VGroup(Circle(radius=0.34, fill_color=BG, fill_opacity=1, stroke_color=C_BAD).move_to(qm1), qm1)
            qm2 = VGroup(Circle(radius=0.34, fill_color=BG, fill_opacity=1, stroke_color=C_BAD).move_to(qm2), qm2)
            self.play(FadeOut(sq), FadeOut(formula2), run_time=0.3)
            self.play(Create(a1), Create(a2), run_time=1.2)
            self.play(FadeIn(qm1, scale=0.5), FadeIn(qm2, scale=0.5), Wiggle(gp), Wiggle(gm), run_time=1.0)
            bad = jp("元に戻せない", size=46, color=C_BAD, weight=BOLD)
            bad_bg = panel(bad, buff=0.2, stroke=C_BAD)
            bad_g = VGroup(bad_bg, bad).move_to(box.get_center())
            self.play(box.animate.set_stroke(C_BAD), FadeIn(bad_g, scale=1.3), run_time=0.7)
            self.play(Indicate(bad_g, color=C_BAD, scale_factor=1.08), run_time=0.8)
            for g in gears:
                g.clear_updaters()
            self.play(FadeOut(VGroup(machine, a1, a2, qm1, qm2, gp, gm, o1, bad_g)), run_time=1.0)

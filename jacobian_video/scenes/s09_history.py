import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *

LINE_Y = 0.35
X0, X1 = -6.2, 6.2
Y0, Y1 = 1930, 2030


def yx(year):
    return X0 + (year - Y0) / (Y1 - Y0) * (X1 - X0)


def card(year, text, color=INK, year_color=ACCENT, size=24):
    y = jp(str(year), size=size + 2, color=year_color, weight=BOLD)
    t = jp(text, size=size, color=color)
    body = VGroup(y, t).arrange(DOWN, buff=0.12)
    bg = panel(body, buff=0.18, stroke=year_color)
    return VGroup(bg, body)


def paper(seed):
    sheet = Rectangle(width=0.8, height=0.9, fill_color=PANEL, fill_opacity=1, stroke_color=INK, stroke_width=2)
    lines = VGroup(*[Line(LEFT * 0.2, RIGHT * 0.2, stroke_color=MUTED, stroke_width=2).shift(DOWN * 0.1 * k)
                     for k in range(4)]).move_to(sheet).shift(DOWN * 0.1)
    title = jp("証明!?", size=13, color=INK).move_to(sheet.get_top() + DOWN * 0.17)
    return VGroup(sheet, lines, title).rotate((seed - 2) * 0.08)


class S09History(NarratedScene):
    SCENE_ID = "s09_history"
    CHAPTER = "第8章"

    def marker(self, year, color=ACCENT):
        x = yx(year)
        return Dot([x, LINE_Y, 0], radius=0.09, color=color)

    def leader(self, year, card_mob, color=MUTED):
        x = yx(year)
        end = card_mob.get_bottom() if card_mob.get_center()[1] > LINE_Y else card_mob.get_top()
        start = np.array([x, LINE_Y, 0])
        return Line(start, end, stroke_color=color, stroke_width=2, stroke_opacity=0.8)

    def build(self):
        axis = Arrow([X0 - 0.3, LINE_Y, 0], [X1 + 0.45, LINE_Y, 0], buff=0, stroke_color=INK,
                     stroke_width=3, max_tip_length_to_length_ratio=0.02)
        ticks = VGroup()
        labels = VGroup()
        for yr in range(1940, 2030, 10):
            ticks.add(Line([yx(yr), LINE_Y - 0.08, 0], [yx(yr), LINE_Y + 0.08, 0], stroke_color=MUTED, stroke_width=2))
            if yr in (1940, 1960, 2000, 2020):
                labels.add(jp(str(yr), size=16, color=MUTED).move_to([yx(yr), LINE_Y - 0.28, 0]))
        tl = VGroup(axis, ticks, labels)

        # 0: Keller 1939
        with self.line(0):
            self.play(Create(axis), run_time=1.2)
            self.play(FadeIn(ticks), FadeIn(labels), run_time=0.6)
            m = self.marker(1939)
            c0 = card(1939, "Keller が提出").move_to([-5.0, 1.55, 0])
            l0 = self.leader(1939, c0)
            self.play(GrowFromCenter(m), Create(l0), FadeIn(c0, shift=UP * 0.2), run_time=1.0)
            self.play(Indicate(c0[1][1], color=ACCENT), run_time=0.9)

        # 1: wrong proofs
        with self.line(1) as d:
            papers = VGroup()
            pos = [(-3.7, 2.6), (-2.75, 2.45), (-1.8, 2.65), (-0.85, 2.5)]
            for k, (x, y) in enumerate(pos):
                papers.add(paper(k).move_to([x, y, 0]))
            years = [1955, 1962, 1968, 1975]
            dots = VGroup(*[Dot([yx(y), LINE_Y, 0], radius=0.05, color=MUTED) for y in years])
            self.play(LaggedStart(*[FadeIn(p, shift=DOWN * 0.3) for p in papers], lag_ratio=0.3),
                      FadeIn(dots), run_time=2.0)
            crosses = VGroup(*[Cross(p, stroke_color=C_BAD, stroke_width=5, scale_factor=0.8) for p in papers])
            self.play(LaggedStart(*[Create(c) for c in crosses], lag_ratio=0.35), run_time=2.2)
            wrong = jp("どれも誤り", size=24, color=C_BAD).next_to(papers, RIGHT, buff=0.25)
            self.play(FadeIn(wrong), run_time=0.5)
            self.wait(max(0, d - 5.4))
            self.play(VGroup(papers, crosses).animate.set_opacity(0.35), wrong.animate.set_opacity(0.5),
                      run_time=0.6)

        # 2: Wang 1980
        with self.line(2):
            m2 = self.marker(1980)
            c2 = card(1980, "2次なら正しい (Wang)", year_color=C_GOOD).move_to([-1.3, 1.45, 0])
            l2 = self.leader(1980, c2)
            self.play(FadeOut(wrong), run_time=0.3)
            self.play(GrowFromCenter(m2), Create(l2), FadeIn(c2, shift=UP * 0.2), run_time=1.0)
            self.play(Circumscribe(c2, color=C_GOOD), run_time=1.2)

        # 3: BCW 1982
        with self.line(3):
            m3 = self.marker(1982)
            c3 = card(1982, "3次の特別な形に帰着\n(Bass–Connell–Wright)").move_to([-1.0, -1.35, 0])
            l3 = self.leader(1982, c3)
            self.play(GrowFromCenter(m3), Create(l3), FadeIn(c3, shift=DOWN * 0.2), run_time=1.1)
            self.play(Indicate(c3, color=ACCENT, scale_factor=1.05), run_time=1.2)

        # 4: Takumi
        with self.line(4):
            q = jp("？", size=60, color=ACCENT, weight=BOLD).next_to(c3, RIGHT, buff=0.25)
            self.play(Wiggle(c3), FadeIn(q, scale=1.5), run_time=1.2)

        # 5: Smale 1998
        with self.line(5):
            m5 = self.marker(1998)
            c5 = card(1998, "Smale の21世紀の問題\n(第16問)").move_to([3.35, 1.55, 0])
            l5 = self.leader(1998, c5)
            self.play(FadeOut(q), run_time=0.3)
            self.play(GrowFromCenter(m5), Create(l5), FadeIn(c5, shift=UP * 0.2), run_time=1.1)
            star = Star(n=5, outer_radius=0.22, color=ACCENT, fill_opacity=1).next_to(c5, UP, buff=0.12)
            self.play(SpinInFromNothing(star), run_time=0.8)

        # 6: Pinchuk 1994 (real, weak) -> counterexample, then 2026 unsolved
        with self.line(6) as d:
            m6 = self.marker(1994, color=C_BAD)
            c6 = card(1994, "実数版（弱い条件）は反例\n(Pinchuk)", color=INK, year_color=C_BAD).move_to([4.15, -1.0, 0])
            l6 = self.leader(1994, c6, color=C_BAD)
            self.play(GrowFromCenter(m6), Create(l6), FadeIn(c6, shift=DOWN * 0.2), run_time=1.1)
            ng = jp("✗", size=40, color=C_BAD, weight=BOLD).next_to(c6, RIGHT, buff=0.12)
            self.play(FadeIn(ng, scale=1.6), Indicate(c6, color=C_BAD, scale_factor=1.05), run_time=1.0)
            self.wait(max(0, d * 0.55 - 2.1))
            # 2026 marker
            x = yx(2026)
            glow = VGroup(*[Dot([x, LINE_Y, 0], radius=0.1 + 0.07 * k, color=ACCENT, fill_opacity=0.5 / (k + 1))
                            for k in range(5)])
            core = Dot([x, LINE_Y, 0], radius=0.11, color=ACCENT)
            lab = VGroup(jp("2026", size=28, color=ACCENT, weight=BOLD), jp("未解決", size=34, color=ACCENT, weight=BOLD)) \
                .arrange(DOWN, buff=0.08)
            lab.move_to([5.9, 2.65, 0])
            lab_bg = panel(lab, buff=0.15, stroke=ACCENT)
            ll = Line([x, LINE_Y, 0], lab_bg.get_bottom(), stroke_color=ACCENT, stroke_width=2.5)
            self.play(FadeIn(glow), GrowFromCenter(core), Create(ll), FadeIn(lab_bg), FadeIn(lab, scale=1.2),
                      run_time=1.0)
            self.play(glow.animate.scale(1.5).set_opacity(0.15), rate_func=there_and_back, run_time=1.2)
            self.play(glow.animate.scale(1.5).set_opacity(0.15), rate_func=there_and_back, run_time=1.2)
        self.play(FadeOut(Group(*[mob for mob in self.mobjects if mob not in self.chrome
                                  and mob not in self.chars.values() and mob is not self.chip
                                  and mob is not self._sub])), run_time=0.8)

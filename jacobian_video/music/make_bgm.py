#!/usr/bin/env python3
"""Generate an original, royalty-free lo-fi / ambient background track.

Everything is synthesized from scratch with numpy/scipy (no samples).

  * key: D major, 75 BPM, 4/4 (1 bar = 3.2 s)
  * progression A: Dmaj9 - Bm7 - Gmaj7 - A7sus4   (I - vi - IV - Vsus)
  * progression B: Gmaj7 - F#m7 - Em7 - A7sus4     (IV - iii - ii - Vsus)
  * voices: FM electric piano, soft additive bell arpeggio, sine/FM bell
    melody fragments, warm detuned pad, sine sub bass, very soft kick and
    hi-hat ticks, synthetic-noise convolution reverb.
  * arrangement changes every 16 bars; content is continuous to the end so
    the file can be trimmed anywhere.
  * mix keeps 1-3 kHz low (peaking cut + gentle low-pass), loudness
    normalized to about -20 LUFS (BS.1770 style, gated), peak <= -6 dBFS.

Usage:  python make_bgm.py [out_dir]
Writes bgm.wav (450 s) and preview.wav (20 s excerpt).
"""
import os
import sys

import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48000
BPM = 75.0
BEAT = 60.0 / BPM
BAR = 4 * BEAT
TOTAL = 450.0
N = int(round(TOTAL * SR))
FADE_IN = 3.0
FADE_OUT = 8.0
TARGET_LUFS = -20.0
PEAK_CEIL_DB = -6.5

rng = np.random.default_rng(20261126)


def mtof(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def env_adsr(n, attack, release, decay_tau=None, sustain=1.0):
    """Smooth envelope: raised-cosine attack, optional exp decay, cosine release."""
    t = np.arange(n) / SR
    e = np.ones(n)
    na = max(1, int(attack * SR))
    na = min(na, n)
    e[:na] = 0.5 - 0.5 * np.cos(np.pi * np.arange(na) / na)
    if decay_tau is not None:
        e *= sustain + (1 - sustain) * np.exp(-np.maximum(t - attack, 0) / decay_tau)
    nr = min(n, max(1, int(release * SR)))
    e[n - nr:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(nr) / nr)
    return e


class Track:
    def __init__(self):
        self.buf = np.zeros(N + SR * 8)

    def add(self, start_s, x):
        i = int(round(start_s * SR))
        if i >= N or i < 0:
            return
        j = min(len(self.buf), i + len(x))
        self.buf[i:j] += x[: j - i]

    def out(self):
        return self.buf[:N]


# ---------------------------------------------------------------- instruments
def epiano(freq, dur, vel):
    """Soft FM electric piano (Rhodes-ish, no tine bark)."""
    length = dur + 1.2
    n = int(length * SR)
    t = np.arange(n) / SR
    idx = 0.9 * vel * np.exp(-t / 0.35) + 0.15
    out = np.zeros(n)
    for det in (-0.06, 0.06):  # two slightly detuned voices -> chorus
        f = freq * 2 ** (det / 12.0)
        ph = rng.uniform(0, 2 * np.pi)
        mod = idx * np.sin(2 * np.pi * f * t + ph)
        out += np.sin(2 * np.pi * f * t + mod)
    out += 0.12 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t / 0.5)
    e = env_adsr(n, 0.012, 0.9, decay_tau=1.4, sustain=0.25)
    # release starts at end of held duration
    rel_start = int(dur * SR)
    rel = np.ones(n)
    nr = n - rel_start
    rel[rel_start:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(nr) / nr)
    return 0.5 * vel * out * e * rel


def soft_bell(freq, dur, vel):
    """Additive mellow bell for arpeggios (mostly fundamental)."""
    n = int((dur + 1.5) * SR)
    t = np.arange(n) / SR
    partials = [(1.0, 1.0, 1.6), (2.0, 0.18, 0.6), (3.0, 0.05, 0.3), (4.01, 0.03, 0.2)]
    out = np.zeros(n)
    for r, a, tau in partials:
        out += a * np.sin(2 * np.pi * freq * r * t + rng.uniform(0, 6.28)) * np.exp(-t / tau)
    e = env_adsr(n, 0.008, 0.6)
    return 0.35 * vel * out * e


def glass_bell(freq, dur, vel):
    """FM bell for melody fragments: inharmonic shimmer, soft attack."""
    n = int((dur + 2.5) * SR)
    t = np.arange(n) / SR
    idx = 0.6 * np.exp(-t / 0.8)
    mod = idx * np.sin(2 * np.pi * freq * 3.5 * t)
    vib = 0.0015 * np.sin(2 * np.pi * 4.8 * t) * np.minimum(t / 0.6, 1)
    car = np.sin(2 * np.pi * freq * t * (1 + vib) + mod)
    car += 0.3 * np.sin(2 * np.pi * freq * 0.5 * t) * np.exp(-t / 1.5)  # warmth
    e = env_adsr(n, 0.02, 1.2, decay_tau=1.8, sustain=0.0)
    return 0.3 * vel * car * e


def pad_note(freq, dur):
    """Warm pad: detuned band-limited saw stack, slow swell."""
    n = int((dur + 2.0) * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for det in (-0.09, 0.0, 0.1):
        f = freq * 2 ** (det / 12.0)
        for h in range(1, 7):
            if f * h > 1200:
                break
            out += (1.0 / h ** 1.6) * np.sin(2 * np.pi * f * h * t + rng.uniform(0, 6.28))
    trem = 1 + 0.06 * np.sin(2 * np.pi * 0.21 * t + rng.uniform(0, 6.28))
    e = env_adsr(n, 1.6, 2.2)
    return 0.12 * out * e * trem


def bass_note(freq, dur, vel=1.0):
    n = int((dur + 0.6) * SR)
    t = np.arange(n) / SR
    out = np.sin(2 * np.pi * freq * t) + 0.15 * np.sin(2 * np.pi * 2 * freq * t)
    e = env_adsr(n, 0.04, 0.5, decay_tau=2.5, sustain=0.6)
    return 0.45 * vel * out * e


def kick(vel):
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    f = 48 + 42 * np.exp(-t / 0.04)
    ph = 2 * np.pi * np.cumsum(f) / SR
    e = env_adsr(n, 0.004, 0.08) * np.exp(-t / 0.16)
    return 0.55 * vel * np.sin(ph) * e


_hat_sos = signal.butter(4, 7500, "highpass", fs=SR, output="sos")


def hat(vel):
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    x = signal.sosfilt(_hat_sos, rng.standard_normal(n))
    e = env_adsr(n, 0.002, 0.03) * np.exp(-t / 0.025)
    return 0.05 * vel * x * e


# ---------------------------------------------------------------- harmony
# (bass midi, EP voicing, scale tones for melody)
CH = {
    "Dmaj9": (38, [54, 57, 61, 64]),
    "Bm7": (35, [54, 57, 59, 62]),
    "Gmaj7": (43, [55, 59, 62, 66]),
    "A7sus": (45, [52, 55, 57, 62]),
    "F#m7": (42, [52, 57, 61, 64]),
    "Em7": (40, [52, 55, 59, 62]),
}
PROG_A = ["Dmaj9", "Bm7", "Gmaj7", "A7sus"]
PROG_B = ["Gmaj7", "F#m7", "Em7", "A7sus"]
PENTA = [69, 71, 73, 76, 78, 81]  # A4 B4 C#5 E5 F#5 A5 (D major pentatonic, mid-high)

# arpeggio patterns: list of (beat offset, voice index, octave shift)
ARP = {
    "A": [(i * 0.5, v, 0) for i, v in enumerate([0, 1, 2, 3, 2, 1, 0, 1])],
    "B": [(0, 0, 0), (0.75, 2, 0), (1.5, 1, 0), (2, 3, 0), (2.75, 2, 0), (3.5, 1, 0)],
    "C": [(0, 0, 0), (1, 2, 0), (1.5, 3, 0), (2.5, 1, 0), (3, 3, 0)],
    "D": [(i * 0.5, v, o) for i, (v, o) in enumerate(
        [(0, 0), (2, 0), (3, 0), (1, 1), (3, 0), (2, 0), (1, 0), (2, 0)])],
}

# melody motifs: (beat offset in 2-bar phrase, pentatonic index, length beats)
MOTIFS = [
    [(0, 3, 1.5), (1.5, 2, 0.5), (2, 1, 2), (5, 0, 1), (6, 1, 2)],
    [(0.5, 1, 1), (1.5, 2, 1), (2.5, 4, 1.5), (4, 3, 3)],
    [(0, 5, 2), (2, 4, 1), (3, 3, 1), (4, 2, 1.5), (5.5, 3, 2.5)],
    [(1, 0, 1), (2, 2, 1), (3, 3, 2), (6, 2, 1), (7, 1, 1)],
]

# sections of 16 bars: settings
SECTIONS = [
    dict(prog="A", ep="whole", arp=None, mel=None, kick=False, hat=False),   # 0 intro
    dict(prog="A", ep="whole", arp="A", mel=None, kick=False, hat=True),
    dict(prog="A", ep="halves", arp="A", mel=0, kick=True, hat=True),
    dict(prog="B", ep="halves", arp="B", mel=1, kick=True, hat=True),
    dict(prog="A", ep="whole", arp="C", mel=2, kick=False, hat=False),       # breather
    dict(prog="A", ep="halves", arp="D", mel=3, kick=True, hat=True),
    dict(prog="B", ep="whole", arp="A", mel=0, kick=True, hat=True),
    dict(prog="A", ep="halves", arp="B", mel=2, kick=True, hat=True),
    dict(prog="A", ep="whole", arp="C", mel=1, kick=False, hat=True),        # wind-down, continuous
    dict(prog="A", ep="whole", arp="A", mel=None, kick=False, hat=False),
]


def build():
    tr = {k: Track() for k in ("ep", "arp", "mel", "pad", "bass", "kick", "hat")}
    nbars = int(np.ceil(TOTAL / BAR)) + 1
    for bar in range(nbars):
        sec = SECTIONS[min(bar // 16, len(SECTIONS) - 1)]
        bar_in_sec = bar % 16
        prog = PROG_A if sec["prog"] == "A" else PROG_B
        # every 8 bars in progression A, swap the 4th chord for variety
        name = prog[bar % 4]
        bass, voicing = CH[name]
        t0 = bar * BAR

        # pad (sustained, overlapping)
        for m in [bass + 12] + voicing[:3]:
            tr["pad"].add(t0 - 0.3, pad_note(mtof(m), BAR))
        # bass
        tr["bass"].add(t0, bass_note(mtof(bass), BAR * 0.9))
        if sec["kick"] and bar_in_sec % 2 == 1:
            tr["bass"].add(t0 + 2.5 * BEAT, bass_note(mtof(bass + 7 if bass < 40 else bass - 5), BEAT * 1.3, 0.6))

        # electric piano chords (slight strum)
        hits = [0.0] if sec["ep"] == "whole" else [0.0, 2.5]
        for h in hits:
            dur = BAR * 0.95 if sec["ep"] == "whole" else (2.4 * BEAT if h == 0 else 1.4 * BEAT)
            for k, m in enumerate(voicing):
                vel = 0.55 * rng.uniform(0.85, 1.0) * (1.0 if h == 0 else 0.75)
                tr["ep"].add(t0 + h * BEAT + k * 0.018 + rng.uniform(0, 0.006), epiano(mtof(m), dur, vel))

        # arpeggio
        if sec["arp"]:
            pat = ARP[sec["arp"]]
            for off, v, o in pat:
                m = voicing[v] + 12 * o + 12
                vel = rng.uniform(0.55, 0.8) * (1.0 if off % 1 == 0 else 0.8)
                tr["arp"].add(t0 + off * BEAT + rng.normal(0, 0.006), soft_bell(mtof(m), 0.35 * BEAT, vel))

        # melody fragments: 2-bar phrases, play on phrases 1 and 3 of each 8-bar block
        if sec["mel"] is not None and bar_in_sec % 8 in (2, 6) and bar_in_sec != 14:
            motif = MOTIFS[(sec["mel"] + bar_in_sec // 8) % len(MOTIFS)]
            shift = rng.integers(-1, 2)
            for off, pi, ln in motif:
                pi = int(np.clip(pi + shift, 0, len(PENTA) - 1))
                tr["mel"].add(t0 + off * BEAT + rng.normal(0, 0.01),
                              glass_bell(mtof(PENTA[pi]), ln * BEAT, rng.uniform(0.6, 0.8)))

        # percussion
        for b in range(4):
            if sec["kick"] and b in (0, 2) and not (b == 2 and bar_in_sec % 4 == 3):
                tr["kick"].add(t0 + b * BEAT, kick(0.9 if b == 0 else 0.7))
            if sec["hat"]:
                tr["hat"].add(t0 + (b + 0.5) * BEAT + rng.normal(0, 0.004), hat(rng.uniform(0.6, 1.0)))
                if b % 2 == 1:
                    tr["hat"].add(t0 + b * BEAT + rng.normal(0, 0.004), hat(rng.uniform(0.25, 0.4)))
    return {k: v.out() for k, v in tr.items()}


def peaking_sos(f0, gain_db, q):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / SR
    alpha = np.sin(w0) / (2 * q)
    b = [1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A]
    a = [1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A]
    return signal.tf2sos(np.array(b) / a[0], np.array(a) / a[0])


def make_ir(seconds=3.2, tau=0.45, predelay=0.022):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    lp = signal.butter(2, 3500, "lowpass", fs=SR, output="sos")
    ir = []
    for _ in range(2):
        x = signal.sosfilt(lp, rng.standard_normal(n)) * np.exp(-t / tau)
        x *= env_adsr(n, 0.03, 0.4)
        x = np.concatenate([np.zeros(int(predelay * SR)), x])
        ir.append(x / np.sqrt(np.sum(x ** 2)))
    return np.stack(ir, 1)


def lufs(x):
    """Integrated loudness, BS.1770-4 (48 kHz K-weighting, gated)."""
    b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
    a1 = [1.0, -1.69065929318241, 0.73248077421585]
    b2 = [1.0, -2.0, 1.0]
    a2 = [1.0, -1.99004745483398, 0.99007225036621]
    y = signal.lfilter(b2, a2, signal.lfilter(b1, a1, x, axis=0), axis=0)
    blk, hop = int(0.4 * SR), int(0.1 * SR)
    p = np.cumsum(np.concatenate([np.zeros((1, y.shape[1])), y ** 2]), axis=0)
    starts = np.arange(0, len(y) - blk, hop)
    ms = (p[starts + blk] - p[starts]) / blk
    z = ms.sum(1)
    l = -0.691 + 10 * np.log10(z + 1e-20)
    g = z[l > -70]
    rel = -0.691 + 10 * np.log10(g.mean()) - 10
    g2 = z[(l > -70) & (l > rel)]
    return -0.691 + 10 * np.log10(g2.mean())


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    tr = build()

    # pan / gain per track (L, R)
    mix = {
        "ep": (1.0, (0.95, 0.85)),
        "arp": (0.8, (0.6, 1.0)),
        "mel": (0.75, (1.0, 0.7)),
        "pad": (0.8, (0.9, 0.9)),
        "bass": (0.9, (1.0, 1.0)),
        "kick": (0.6, (1.0, 1.0)),
        "hat": (0.6, (0.7, 1.0)),
    }
    dry = np.zeros((N, 2))
    hats = np.zeros((N, 2))  # bypasses the bus low-pass so ticks stay airy
    send = np.zeros((N, 2))
    sends = {"ep": 0.35, "arp": 0.5, "mel": 0.6, "pad": 0.4, "bass": 0.05, "kick": 0.05, "hat": 0.15}
    for k, (g, (gl, gr)) in mix.items():
        x = tr[k] * g
        st = np.stack([x * gl, x * gr], 1)
        if k == "hat":
            hats += st
        else:
            dry += st
        send += st * sends[k]

    ir = make_ir()
    wet = np.stack([signal.oaconvolve(send[:, c], ir[:, c])[:N] for c in range(2)], 1)
    full = dry + 0.55 * wet

    # tone shaping: HP 30 Hz, LP ~5 kHz (gentle), cut 1-3 kHz region for speech
    sos = np.vstack([
        signal.butter(2, 30, "highpass", fs=SR, output="sos"),
        signal.butter(2, 5200, "lowpass", fs=SR, output="sos"),
        peaking_sos(1900, -6.0, 0.6),
        peaking_sos(3000, -3.0, 1.0),
    ])
    full = signal.sosfiltfilt(sos, full, axis=0) + 0.5 * hats

    # gentle mid/side widening of the reverb-ish content
    m = 0.5 * (full[:, 0] + full[:, 1])
    s = 0.5 * (full[:, 0] - full[:, 1]) * 1.2
    full = np.stack([m + s, m - s], 1)

    # fades (raised cosine)
    t = np.arange(N) / SR
    fin = np.clip(t / FADE_IN, 0, 1)
    fout = np.clip((TOTAL - t) / FADE_OUT, 0, 1)
    full *= ((0.5 - 0.5 * np.cos(np.pi * fin)) * (0.5 - 0.5 * np.cos(np.pi * fout)))[:, None]

    # loudness normalize, then peak ceiling
    loud = lufs(full)
    full *= 10 ** ((TARGET_LUFS - loud) / 20)
    pk = np.max(np.abs(full))
    ceil = 10 ** (PEAK_CEIL_DB / 20)
    if pk > ceil:
        full *= ceil / pk
    loud = lufs(full)
    pk_db = 20 * np.log10(np.max(np.abs(full)))

    pcm = np.round(np.clip(full, -1, 1) * 32767).astype(np.int16)
    wavfile.write(os.path.join(out_dir, "bgm.wav"), SR, pcm)

    # 20 s preview from a full section (around 2:50), short fades
    a = int(166.4 * SR)
    pv = full[a:a + 20 * SR].copy()
    nf = int(0.5 * SR)
    r = 0.5 - 0.5 * np.cos(np.pi * np.arange(nf) / nf)
    pv[:nf] *= r[:, None]
    pv[-nf:] *= r[::-1, None]
    wavfile.write(os.path.join(out_dir, "preview.wav"), SR,
                  np.round(pv * 32767).astype(np.int16))
    print(f"duration {N / SR:.2f}s  loudness {loud:.2f} LUFS  peak {pk_db:.2f} dBFS")


if __name__ == "__main__":
    main()

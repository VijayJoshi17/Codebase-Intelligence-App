"""Synthesises soundtrack.wav for promo.html: background music plus a sound
for every on-screen motion. No samples, numpy + scipy only, fully
deterministic, so the audio always lines up with the frames.

Every cue time below is taken from the animation timings in promo.html.
"""
import wave

import numpy as np
from scipy import signal

SR = 44100
DUR = 44.5
N = int(SR * DUR)
T = np.arange(N) / SR
rng = np.random.default_rng(11)

music = np.zeros((N, 2))
sfx = np.zeros((N, 2))
duck = np.ones(N)  # music gain, dipped under big hits


# ---------------------------------------------------------------- helpers
def place(bus, sig, at, gain=1.0):
    if sig.ndim == 1:
        sig = np.column_stack([sig, sig])
    i = int(round(at * SR))
    if i < 0:
        sig, i = sig[-i:], 0
    j = min(N, i + len(sig))
    if i < N:
        bus[i:j] += sig[: j - i] * gain


def pan(mono, p):
    """p in [-1, 1], scalar or per-sample array; equal-power."""
    a = (np.asarray(p) + 1) * np.pi / 4
    return np.column_stack([mono * np.cos(a), mono * np.sin(a)])


def env(n, a=0.002, d=0.2):
    x = np.arange(n) / SR
    return np.minimum(1, x / max(a, 1e-5)) * np.exp(-x / d)


def butter(x, kind, f, order=2):
    sos = signal.butter(order, f, btype=kind, fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def svf_sweep(x, f0, f1, q=2.0, mode="bp", curve=1.0):
    """State-variable filter whose cutoff sweeps exponentially f0 -> f1."""
    n = len(x)
    k = (np.arange(n) / max(1, n - 1)) ** curve
    fc = f0 * (f1 / f0) ** k
    g = np.tan(np.pi * np.minimum(fc, SR * 0.45) / SR)
    r = 1.0 / q
    y = np.empty(n)
    s1 = s2 = 0.0
    for i in range(n):
        gi = g[i]
        hp = (x[i] - (r + gi) * s1 - s2) / (1 + r * gi + gi * gi)
        bp = gi * hp + s1
        lp = gi * bp + s2
        s1 = gi * hp + bp
        s2 = gi * bp + lp
        y[i] = bp if mode == "bp" else (lp if mode == "lp" else hp)
    return y


def noise(n):
    return rng.standard_normal(n)


def saw(freq, n, bright=12, phase=0.0):
    x = np.arange(n) / SR
    out = np.zeros(n)
    for k in range(1, 24):
        if freq * k > 16000:
            break
        out += np.sin(2 * np.pi * freq * k * x + phase * k) / k * np.exp(-k / bright)
    return out


# ---------------------------------------------------------------- SFX
def whoosh(at, dur=0.6, f0=300, f1=3500, p0=-0.6, p1=0.6, gain=0.5, peak=0.65):
    n = int(dur * SR)
    x = np.arange(n) / n
    w = svf_sweep(noise(n), f0, f1, q=1.4)
    e = np.where(x < peak, (x / peak) ** 2, ((1 - x) / (1 - peak)) ** 1.5)
    place(sfx, pan(w * e, np.linspace(p0, p1, n)), at - dur * peak, gain)


def hit(at, gain=1.0, sub=50, length=1.6, bright=2500, p=0.0, duck_amt=0.55):
    n = int(length * SR)
    x = np.arange(n) / SR
    f = sub + sub * 1.8 * np.exp(-x * 22)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.001, length * 0.28)
    crack = butter(noise(n), "lowpass", bright) * env(n, 0.0005, 0.06) * 1.3
    click = butter(noise(n), "highpass", 3000) * env(n, 0.0002, 0.004) * 0.8
    place(sfx, pan(np.tanh((body * 1.2 + crack + click) * 1.4), p), at, gain)
    i = int(at * SR)
    m = min(N - i, int(1.2 * SR))
    if m > 0:
        duck[i:i + m] = np.minimum(duck[i:i + m], 1 - duck_amt * np.exp(-np.arange(m) / SR / 0.35))


def reverse_swell(end, dur=1.3, gain=0.5):
    n = int(dur * SR)
    tail = butter(noise(n), "highpass", 1200) * env(n, 0.001, 0.4)
    tail = tail[::-1]
    sw = svf_sweep(noise(n), 400, 9000, q=0.9, curve=2) * np.linspace(0, 1, n) ** 3
    place(sfx, pan(tail * 0.7 + sw * 0.5, 0), end - dur, gain)


def tick(at, f=2200, gain=0.25, p=0.0, d=0.018):
    n = int(0.08 * SR)
    x = np.arange(n) / SR
    s = np.sin(2 * np.pi * f * x) * env(n, 0.0005, d)
    place(sfx, pan(s, p), at, gain)


def key(at, p=0.0, gain=0.3):
    n = int(0.12 * SR)
    v = rng.uniform(0.75, 1.15)
    click = butter(noise(n), "highpass", 4000) * env(n, 0.0002, 0.003) * 0.9
    thock = butter(noise(n), "bandpass", [700 * v, 2200 * v]) * env(n, 0.0005, 0.018)
    body = np.sin(2 * np.pi * 180 * v * np.arange(n) / SR) * env(n, 0.001, 0.012) * 0.6
    place(sfx, pan(click + thock + body, p + rng.uniform(-0.08, 0.08)), at, gain * v)
    place(sfx, pan(click * 0.35 + thock * 0.25, p), at + rng.uniform(0.06, 0.09), gain * 0.6)


def pop(at, f=900, gain=0.18, p=0.0):
    n = int(0.12 * SR)
    x = np.arange(n) / SR
    fr = f * (0.55 + 0.45 * (1 - np.exp(-x * 90)))
    s = np.sin(2 * np.pi * np.cumsum(fr) / SR) * env(n, 0.001, 0.035)
    place(sfx, pan(s, p), at, gain)


def chime(at, f=1318.5, gain=0.18, p=0.0, d=0.5):
    n = int(1.6 * SR)
    x = np.arange(n) / SR
    s = sum(a * np.sin(2 * np.pi * f * m * x) * np.exp(-x / (d / m ** 0.6)) for m, a in ((1, 1), (2.01, 0.35), (2.76, 0.22), (5.4, 0.08)))
    place(sfx, pan(s * env(n, 0.001, 10), p), at, gain)


def zap(at, dur=0.4, f0=400, f1=2400, gain=0.16, p0=0.0, p1=0.0):
    n = int(dur * SR)
    x = np.arange(n) / n
    fr = f0 * (f1 / f0) ** x
    ph = 2 * np.pi * np.cumsum(fr) / SR
    s = np.sin(ph + 2.5 * np.sin(ph * 3.01)) * np.sin(np.pi * x) ** 0.6
    s += svf_sweep(noise(n), f0 * 2, f1 * 2, q=4) * 0.35 * np.sin(np.pi * x)
    place(sfx, pan(s, np.linspace(p0, p1, n)), at, gain)


def swipe(at, dur=0.5, gain=0.3, p0=-0.5, p1=0.5):
    """Highlighter marker dragged across paper."""
    n = int(dur * SR)
    x = np.arange(n) / n
    grain = 1 + 0.5 * butter(noise(n), "lowpass", 40) * 6
    s = svf_sweep(noise(n), 1800, 5200, q=1.8) * grain
    e = np.minimum(1, x / 0.08) * np.minimum(1, (1 - x) / 0.25)
    place(sfx, pan(s * e, np.linspace(p0, p1, n)), at, gain)


def data_stream(a, b, rate=40, gain=0.08, p=0.0):
    t = a
    while t < b:
        tick(t, rng.choice([2600, 3100, 3500, 4200]), gain * rng.uniform(0.5, 1), p + rng.uniform(-0.3, 0.3), d=0.006)
        t += rng.exponential(1 / rate)


def counter_roll(a, b, gain=0.12, p=0.0):
    """Ticks that slow down with the ease-out of a rolling counter."""
    t = a
    while t < b:
        k = (t - a) / (b - a)
        tick(t, 2800 - 900 * k, gain * (1 - 0.5 * k), p, d=0.008)
        t += 0.022 + 0.16 * k ** 2


def rise_tone(a, b, f0, f1, gain=0.08, p=0.0):
    n = int((b - a) * SR)
    x = np.arange(n) / n
    fr = f0 * (f1 / f0) ** x
    s = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.sin(np.pi * x) ** 0.5
    place(sfx, pan(s, p), a, gain)


# ---------------------------------------------------------------- MUSIC
BPM = 120
BEAT = 60 / BPM
CH = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)]  # Am F C G (midi)
ROOT = [45, 41, 48, 43]
mtof = lambda m: 440 * 2 ** ((m - 69) / 12)
chord_at = lambda t: int(t // (8 * BEAT)) % 4  # 4 s per chord


def pad_layer(a, b, gain, bright=5):
    k = int(a // 4)
    t = a
    while t < b:
        seg_end = min(b, (int(t // 4) + 1) * 4.0)
        n = int((seg_end - t) * SR)
        ch = CH[chord_at(t)]
        L = np.zeros(n)
        R = np.zeros(n)
        for m in ch:
            for det, side in ((-0.09, 0), (0.0, 2), (0.09, 1)):
                v = saw(mtof(m + 12 + det), n, bright, phase=rng.uniform(0, 6))
                if side in (0, 2):
                    L += v
                if side in (1, 2):
                    R += v
        x = np.arange(n) / SR
        fade = np.minimum(1, np.minimum(x / 0.25, (seg_end - t - x) / 0.25))
        place(music, np.column_stack([L, R]) * fade[:, None] * 0.08, t, gain)
        t = seg_end
        k += 1


def kick(at, gain=0.9):
    n = int(0.4 * SR)
    x = np.arange(n) / SR
    f = 46 + 120 * np.exp(-x * 30)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.001, 0.15)
    s += butter(noise(n), "highpass", 2000) * env(n, 0.0002, 0.003) * 0.3
    place(music, s, at, gain)


def hat(at, gain=0.1, d=0.03, p=0.2):
    n = int(0.15 * SR)
    s = butter(noise(n), "highpass", 7500) * env(n, 0.0003, d)
    place(music, pan(s, p), at, gain)


def clap(at, gain=0.3):
    n = int(0.35 * SR)
    w = butter(noise(n), "bandpass", [900, 3200])
    e = sum(env(n, 0.0005, 0.01) * (np.arange(n) >= int(k * SR)) for k in (0, 0.01, 0.021))
    place(music, w * (e + env(n, 0.001, 0.11)), at, gain)


def pluck(at, midi, gain=0.12, bright=6, p=0.0, d=0.18):
    n = int(0.5 * SR)
    s = saw(mtof(midi), n, bright) * env(n, 0.002, d)
    place(music, pan(s, p), at, gain)


def bass(at, midi, length, gain=0.35):
    n = int(length * SR)
    x = np.arange(n) / SR
    f = mtof(midi)
    s = np.sin(2 * np.pi * f * x) + 0.25 * np.sin(2 * np.pi * f * 2 * x) + 0.1 * saw(f, n, 4)
    place(music, s * env(n, 0.004, length * 0.6), at, gain)


# drone through the intro, with a heartbeat on each headline slam
n0 = int(8.0 * SR)
drone = (np.sin(2 * np.pi * 55 * T[:n0]) + 0.5 * np.sin(2 * np.pi * 82.4 * T[:n0]) + 0.2 * saw(110, n0, 3))
drone *= np.interp(T[:n0], [0, 1, 4.6, 6.5, 7.95, 8.0], [0, 0.6, 0.9, 0.4, 0.1, 0])
place(music, drone, 0, 0.18)
pad_layer(0, 7.9, 0.35, bright=2)
pad_layer(8.0, 33.4, 0.55, bright=5)
pad_layer(33.4, 39.0, 0.45, bright=3)
pad_layer(39.0, DUR, 0.6, bright=4)

# intro arp: muted, filtered, building tension
t = 0.0
i = 0
while t < 4.6:
    ch = CH[chord_at(t)]
    pluck(t, ch[i % 3] + 24, 0.05 + 0.05 * t / 4.6, bright=2 + t, p=(-0.4, 0.4)[i % 2], d=0.1)
    t += BEAT / 4
    i += 1

# logo section: bell motif over the pad
for k, (dt, m) in enumerate(((0.0, 76), (0.5, 79), (1.0, 83), (1.5, 81), (2.0, 76))):
    chime(8.25 + dt, mtof(m), 0.09, p=(-0.3, 0.3)[k % 2], d=0.9)

# groove from the indexing scene to the stats
beat = 10.8
step = 0
while beat < 33.4 - 1e-6:
    b = round((beat - 10.8) / BEAT)
    kick(beat, 0.85 if beat < 16.8 else 1.0)
    r = ROOT[chord_at(beat)]
    bass(beat, r - 12, BEAT * 0.45, 0.32)
    bass(beat + BEAT / 2, r, BEAT * 0.4, 0.22)
    if beat >= 16.8:
        hat(beat + BEAT / 2, 0.12, 0.035, 0.25)
        hat(beat + BEAT / 4, 0.045, 0.012, -0.25)
        hat(beat + 3 * BEAT / 4, 0.045, 0.012, -0.25)
    if beat >= 23.2 and b % 2 == 1:
        clap(beat, 0.32)
    # 16th arp, filter opens over the product scenes
    bright = 2 + 10 * min(1, (beat - 10.8) / 18)
    ch = CH[chord_at(beat)]
    for s in range(4):
        idx = (step + s) % 6
        m = (ch + tuple(c + 12 for c in ch))[idx] + 12
        pluck(beat + s * BEAT / 4, m, 0.055, bright, p=(-0.5, 0.5)[s % 2], d=0.12)
    step += 4
    beat += BEAT

# sidechain pump on pad + arp while the kick runs
pump = np.ones(N)
for kb in np.arange(10.8, 33.4, BEAT):
    i = int(kb * SR)
    m = min(N - i, int(BEAT * SR))
    pump[i:i + m] = 1 - 0.45 * np.exp(-np.arange(m) / SR / 0.11)
music *= pump[:, None]

# stats: sustained bass under the slams, end card resolves on A
for k in range(4):
    bass(33.45 + k * 1.4, ROOT[0] - 12 if k % 2 == 0 else ROOT[1] - 12, 1.35, 0.4)
bass(39.0, ROOT[0] - 12, 5.0, 0.45)
for k, (dt, m) in enumerate(((1.1, 81), (1.6, 84), (2.1, 88), (2.9, 86), (3.4, 81))):
    chime(39.0 + dt, mtof(m), 0.08, p=(-0.3, 0.3)[k % 2], d=1.2)


# ---------------------------------------------------------------- SFX CUES
# S1: code wall rush, accelerating, then a tape-stop style slow-down
n = int(5.6 * SR)
x = np.arange(n) / SR
wall_speed = np.where(x < 4.6, 0.15 + 0.85 * (x / 4.6) ** 1.6, np.exp(-(x - 4.6) * 4))
# cutoff follows speed: crossfade a dark and a bright layer
dark = butter(noise(n), "lowpass", 500)
brightn = butter(noise(n), "bandpass", [1500, 7000])
mix = dark * (0.6 + 0.4 * wall_speed) + brightn * wall_speed ** 1.5
place(sfx, np.column_stack([mix, butter(noise(n), "lowpass", 500) * (0.6 + 0.4 * wall_speed) + butter(noise(n), "bandpass", [1500, 7000]) * wall_speed ** 1.5]) * (wall_speed * np.minimum(1, x / 0.4))[:, None], 0, 0.11)

for at, big in ((0.15, 0.7), (1.6, 0.8), (3.05, 1.0)):
    whoosh(at, 0.35, 300, 2500, 0, 0, 0.35)
    hit(at, 0.55 * big, sub=48, length=1.2, duck_amt=0.3)
counter_roll(0.2, 1.2, 0.1)
counter_roll(1.65, 2.6, 0.1)
# rising hum under the "Nobody knows" line
rise_tone(3.05, 4.7, 110, 220, 0.05)

# S2: hero line appears, marker swipe, captions, zoom riser into the logo hit
chime(4.95, 1760, 0.08, d=0.35)
swipe(5.6, 0.6, 0.42, -0.45, 0.45)
tick(5.95, 1400, 0.12, -0.1)
tick(6.72, 1200, 0.12, 0.2)
rise_tone(5.3, 7.98, 160, 1400, 0.07)
whoosh(7.95, 2.6, 150, 7000, -0.2, 0.2, 0.5, peak=0.97)
reverse_swell(8.0, 1.4, 0.55)

# S3: logo hit, spin, stroke draw, letter cascade, tagline, highlighter
hit(8.0, 1.0, sub=40, length=2.6, bright=3500, duck_amt=0.7)
whoosh(8.4, 0.65, 400, 3000, -0.5, 0.5, 0.35)
zap(8.3, 0.6, 300, 1500, 0.06)
for i in range(21):
    tick(8.4 + i * 0.028, 1800 + i * 45, 0.06, -0.7 + 1.4 * i / 20, d=0.01)
whoosh(9.15, 0.45, 600, 3500, 0, 0, 0.18)
swipe(9.55, 0.42, 0.38, 0.1, 0.6)
whoosh(10.75, 0.5, 2500, 400, 0, 0, 0.3)

# S4: captions, URL box, typing, button, cards, steps, counters
tick(10.95, 1500, 0.15)
tick(11.55, 1250, 0.13)
whoosh(11.25, 0.5, 300, 2000, 0, 0, 0.25)
for i in range(32):
    key(11.45 + i * (0.95 / 32), p=-0.35 + 0.6 * i / 31, gain=0.28)
# Index button: mechanical press + glow bloom
key(12.6, 0.3, 0.6)
hit(12.62, 0.25, sub=90, length=0.4, bright=1500, p=0.3, duck_amt=0.15)
rise_tone(12.62, 13.4, 300, 900, 0.05, 0.3)
for i in range(4):
    whoosh(13.0 + i * 0.09, 0.35, 500, 2500, -0.6 + 0.4 * i, -0.6 + 0.4 * i, 0.12)
data_stream(12.9, 13.5, 30, 0.07, -0.55)
counter_roll(13.5, 14.5, 0.1, -0.2)
data_stream(14.6, 15.45, 45, 0.06, 0.2)
counter_roll(14.6, 15.45, 0.08, 0.2)
rise_tone(15.5, 16.3, 400, 1600, 0.06, 0.55)
for i, (at, m) in enumerate(((13.5, 76), (14.6, 79), (15.5, 81), (16.3, 84))):
    chime(at, mtof(m), 0.12, p=-0.55 + 0.37 * i, d=0.4)
whoosh(16.85, 0.55, 3000, 300, 0, 0, 0.35)

# S5: graph nodes pop in, edges draw, clusters tint, query path zaps
node_times = [(17.0 + 1.4 * k / 80) for k in range(80)]
penta = [72, 74, 76, 79, 81, 84, 86, 88]
for k, at in enumerate(node_times[::2]):
    pop(at + rng.uniform(-0.02, 0.02), mtof(penta[k % len(penta)] + 0), 0.1, p=rng.uniform(0.0, 0.8))
n = int(2.2 * SR)
edge_tex = svf_sweep(noise(n), 2000, 6000, q=6) * np.sin(np.pi * np.arange(n) / n) ** 2
place(sfx, pan(edge_tex, 0.4), 17.5, 0.06)
whoosh(20.1, 0.9, 500, 6000, -0.3, 0.6, 0.18)
for k, m in enumerate((69, 72, 76, 79, 84)):
    chime(19.75 + k * 0.08, mtof(m), 0.05, p=0.4, d=0.6)
for i in range(4):
    zap(21.2 + i * 0.32, 0.45, 500 + i * 150, 2600 + i * 300, 0.12, 0.2, 0.6)
    tick(21.2 + i * 0.32 + 0.44, 3200, 0.1, 0.6, d=0.01)
whoosh(23.15, 0.55, 3000, 300, 0, 0, 0.3)

# S6: window rises, typing, send, trace rows, streaming answer, citation, code panel
whoosh(23.55, 0.7, 250, 2200, 0, 0, 0.35)
for i in range(31):
    key(23.9 + i * (1.1 / 31), p=-0.1 + 0.25 * i / 30, gain=0.26)
key(25.05, 0.45, 0.5)
whoosh(25.35, 0.45, 600, 4500, 0, 0, 0.28)
for i in range(5):
    a = 25.6 + i * 0.5
    whoosh(a + 0.15, 0.25, 800, 3000, -0.6, -0.2, 0.08)
    tick(a + 0.35, 2093, 0.1, -0.3, d=0.03)
    tick(a + 0.39, 2637, 0.07, -0.3, d=0.04)
data_stream(28.1, 30.3, 28, 0.06, -0.1)
key(30.45, -0.2, 0.5)
chime(30.47, 1975.5, 0.08, -0.2, d=0.3)
whoosh(30.95, 0.6, 2500, 500, 0.9, 0.3, 0.32)
swipe(31.15, 0.5, 0.25, 0.1, 0.5)
rise_tone(31.2, 33.3, 120, 240, 0.04)
whoosh(33.3, 0.5, 3000, 300, 0, 0, 0.3)

# S7: four stat slams with a shake and the amber rule
for i in range(4):
    a = 33.45 + i * 1.4
    whoosh(a + 0.02, 0.3, 4000, 400, 0, 0, 0.35, peak=0.9)
    hit(a, 0.9, sub=45 + i * 4, length=1.3, bright=3000, duck_amt=0.6)
    swipe(a + 0.15, 0.5, 0.12, -0.3, 0.3)

# S8: end card
reverse_swell(39.0, 1.0, 0.45)
hit(39.0, 1.1, sub=38, length=3.5, bright=3500, duck_amt=0.75)
pop(39.08, 600, 0.2)
whoosh(39.55, 0.6, 400, 3000, 0, 0, 0.25)
swipe(40.1, 0.45, 0.4, -0.1, 0.6)
tick(40.65, 1500, 0.1)
tick(41.05, 1300, 0.1)

# ---------------------------------------------------------------- MIX
# small room reverb, stereo decorrelated
ir_n = int(1.8 * SR)
ir_x = np.arange(ir_n) / SR
irL = butter(noise(ir_n), "lowpass", 6000) * np.exp(-ir_x / 0.35)
irR = butter(noise(ir_n), "lowpass", 6000) * np.exp(-ir_x / 0.35)
irL /= np.sqrt(np.sum(irL ** 2))
irR /= np.sqrt(np.sum(irR ** 2))


def reverb(bus, send):
    wet = np.column_stack([signal.fftconvolve(bus[:, 0], irL)[:N], signal.fftconvolve(bus[:, 1], irR)[:N]])
    return bus + wet * send


music = reverb(music, 0.35) * duck[:, None]
sfx = reverb(sfx, 0.25)
# keep the groove under the UI sounds in the product scenes
music *= np.interp(T, [0, 10.6, 11.0, 33.2, 33.5, DUR], [1, 1, 0.36, 0.36, 0.75, 0.75])[:, None]
sfx *= np.interp(T, [0, 10.6, 11.0, 33.2, 33.5, DUR], [1, 1, 1.5, 1.5, 1, 1])[:, None]
music = butter(music.T, "highpass", 30).T
out = music * 0.9 + sfx * 1.0
out = np.tanh(out * 1.6) / 1.6  # soft clip glue
out *= np.interp(T, [0, 0.03, DUR - 1.3, DUR], [0, 1, 1, 0])[:, None]
out /= np.max(np.abs(out)) * 1.06
pcm = (out * 32767).astype(np.int16)
with wave.open("soundtrack.wav", "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print("wrote soundtrack.wav", DUR, "s")

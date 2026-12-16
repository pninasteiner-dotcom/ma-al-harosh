"""Synthesize music + sound effects for the animation from cues.json -> soundtrack.wav"""
import json, wave, sys
import numpy as np

SR = 44100
D = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'cues.json'))
END = D['T_END'] + 0.3
N = int(END * SR)
music = np.zeros(N)
sfx = np.zeros(N)
rng = np.random.default_rng(7)


def tt(d):
    return np.arange(int(d * SR)) / SR


def place(buf, t0, sig, gain=1.0):
    i = int(t0 * SR)
    if i >= N or i + len(sig) <= 0:
        return
    j = min(N, i + len(sig))
    buf[i:j] += sig[: j - i] * gain


def band(sig, lo, hi):
    F = np.fft.rfft(sig)
    f = np.fft.rfftfreq(len(sig), 1 / SR)
    F[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(F, len(sig))


def noise(d):
    return rng.standard_normal(int(d * SR))


def midi(n):
    return 440 * 2 ** ((n - 69) / 12)


# ---------- instruments ----------
def kick(g=1.0):
    t = tt(0.32)
    f = 48 + 110 * np.exp(-t / 0.035)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return g * np.sin(ph) * np.exp(-t / 0.16)


def clap(g=1.0):
    t = tt(0.22)
    n = band(noise(0.22), 900, 5000)
    env = np.exp(-t / 0.06) + 0.6 * np.exp(-np.maximum(t - 0.012, 0) / 0.05) * (t > 0.012)
    return g * 0.5 * n * env / (np.abs(n).max() + 1e-9)


def hat(g=1.0, d=0.05):
    t = tt(d)
    n = band(noise(d), 6000, 16000)
    return g * 0.35 * n / (np.abs(n).max() + 1e-9) * np.exp(-t / (d / 3))


def pluck(note, g=1.0, d=0.6):
    t = tt(d)
    f = midi(note)
    s = (np.sin(2 * np.pi * f * t) * np.exp(-t / 0.28) + 0.45 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t / 0.12)
         + 0.2 * np.sin(2 * np.pi * 3.01 * f * t) * np.exp(-t / 0.07))
    att = np.minimum(1, t / 0.004)
    return g * 0.35 * s * att


def bass(note, d, g=1.0):
    t = tt(d)
    f = midi(note)
    s = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t) + 0.12 * np.sin(2 * np.pi * 3 * f * t)
    env = np.minimum(1, t / 0.01) * np.exp(-t / (d * 0.7))
    return g * 0.45 * s * env


def pad(notes, d, g=1.0):
    t = tt(d)
    s = np.zeros_like(t)
    for n in notes:
        f = midi(n)
        for det in (-0.12, 0.12):
            s += np.sin(2 * np.pi * f * (1 + det / 100) * t)
    env = np.minimum(1, t / 1.2) * np.minimum(1, (d - t) / 0.8)
    return g * 0.05 * s * env


def blip(f0, f1, d=0.12, g=1.0):
    t = tt(d)
    f = f0 * (f1 / f0) ** (t / d)
    return g * 0.4 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (d / 3)) * np.minimum(1, t / 0.003)


def whoosh(d=0.3, lo=300, hi=3000, g=1.0):
    t = tt(d)
    n = noise(d)
    out = np.zeros_like(n)
    steps = 12
    L = len(n) // steps + 1
    for k in range(steps):
        c = lo * (hi / lo) ** (k / steps)
        part = band(n, c * 0.6, c * 1.6)
        out[k * L:(k + 1) * L] = part[k * L:(k + 1) * L]
    env = np.sin(np.pi * t / d) ** 2
    return g * 0.5 * out / (np.abs(out).max() + 1e-9) * env


def click(g=1.0, lo=1500, hi=6000, d=0.03):
    t = tt(d)
    n = band(noise(d), lo, hi)
    return g * 0.6 * n / (np.abs(n).max() + 1e-9) * np.exp(-t / (d / 5))


def bell(f, d=1.4, g=1.0):
    t = tt(d)
    s = np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t / 0.3) + 0.25 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t / 0.15)
    return g * 0.25 * s * np.exp(-t / 0.5)


def piano(note, d=4.0, g=1.0):
    t = tt(d)
    f = midi(note)
    s = sum(a * np.sin(2 * np.pi * f * h * t) * np.exp(-t / (1.6 / h)) for h, a in ((1, 1), (2, .5), (3, .25), (4, .12)))
    return g * 0.3 * s * np.minimum(1, t / 0.005)


# ---------- music for the field section ----------
CHORDS = [(48, [60, 64, 67, 72]), (45, [57, 60, 64, 69]), (41, [57, 60, 65, 69]), (43, [55, 59, 62, 67])]  # C Am F G
ARP = [0, 1, 2, 3, 2, 1, 3, 2]
for idx, s in enumerate(D['scenes']):
    t0, dur, tier = s['start'], s['dur'], s['tier']
    beat = dur / 4
    root, tones = CHORDS[idx % 4]
    up = {'slow': 0, 'medium': 0, 'fast': 2}[tier]
    for b in range(4):
        tb = t0 + b * beat
        if tier == 'fast' or b in (0, 2):
            place(music, tb, kick(0.9))
        if b in (1, 3):
            place(music, tb, clap(0.8 if tier != 'slow' else 0.55))
        sub = 2 if tier == 'slow' else 4
        for h in range(sub):
            place(music, tb + h * beat / sub, hat(0.5 if h % 2 else 0.8))
        if b in (0, 2):
            place(music, tb, bass(root + up - 12 + 12, beat * 2, 0.9))
        for h in range(2):
            n = tones[ARP[(b * 2 + h) % 8]] + up + (12 if tier != 'slow' and h else 0)
            place(music, tb + h * beat / 2, pluck(n, 0.7, 0.5))

# ---------- cues ----------
for e in D['events']:
    t, k = e['t'], e['type']
    if k == 'pop':
        p = e.get('p', 0); place(sfx, t, blip(500 + 150 * p, 900 + 200 * p, 0.1), 0.8)
    elif k == 'bubble':
        place(sfx, t, blip(700, 1100, 0.09), 0.8); place(sfx, t + 0.05, blip(1100, 1400, 0.07), 0.4)
    elif k == 'send':
        place(sfx, t, whoosh(0.22, 800, 5000), 0.5); place(sfx, t + 0.1, blip(900, 1300, 0.08), 0.6)
    elif k == 'breath':
        d = e['d']; tb = tt(d); n = band(noise(d), 200, 2500)
        env = np.where(tb < 1.15, np.sin(np.pi / 2 * tb / 1.15) ** 2, np.clip(1 - (tb - 1.2) / 0.75, 0, 1) ** 2 * (tb > 1.2))
        place(sfx, t, 0.22 * n / np.abs(n).max() * env)
    elif k == 'narr':
        place(sfx, t, pluck(67, 0.25, 0.9)); place(sfx, t + 0.04, pluck(74, 0.15, 0.9))
    elif k == 'brace':
        d = e['d']; tb = tt(d); n = band(noise(d), 120, 900)
        place(sfx, t, 0.10 * n / np.abs(n).max() * (0.6 + 0.4 * np.sin(2 * np.pi * 9 * tb)) * np.minimum(1, tb / 0.3) * np.minimum(1, (d - tb) / 0.3))
        tb2 = tt(d); place(music, t, 0.06 * np.sin(2 * np.pi * 55 * tb2) * np.minimum(1, tb2 / 0.4) * np.minimum(1, (d - tb2) / 0.3))
    elif k == 'hop':
        g = 0.5 if e.get('small') else 0.8
        tb = tt(0.18); place(sfx, t, g * 0.7 * np.sin(2 * np.pi * np.cumsum(120 + 260 * np.exp(-tb / 0.03)) / SR) * np.exp(-tb / 0.06))
        place(sfx, t - 0.12, blip(300, 620, 0.12), 0.35 * g)
    elif k == 'knock':
        # hollow eggshell knock: resonant tone + click
        tb = tt(0.16)
        tone = sum(a * np.sin(2 * np.pi * f * tb) for f, a in ((720, 1), (1530, .5), (2410, .25))) * np.exp(-tb / 0.03)
        place(sfx, t, 0.9 * tone / 1.75); place(sfx, t, click(0.9, 1500, 6000, 0.02))
        tb2 = tt(0.25); place(sfx, t, 0.6 * np.sin(2 * np.pi * 95 * tb2) * np.exp(-tb2 / 0.05))
    elif k == 'wobble':
        tb = tt(0.6); f = 260 * (1 + 0.18 * np.sin(2 * np.pi * 11 * tb) * np.exp(-tb / 0.25))
        place(sfx, t, 0.35 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tb / 0.2))
    elif k == 'speak':
        base = 520 if e.get('p') else 380
        for j, (dt, m) in enumerate(((0, 1), (0.09, 1.25), (0.17, 1.1), (0.26, 1.4))):
            place(sfx, t + dt, blip(base * m, base * m * 1.15, 0.08), 0.45)
    elif k == 'morph':
        d = {'slow': .45, 'medium': .32, 'fast': .2}[e['tier']]
        place(sfx, t, whoosh(d, 250, 3500), 0.3); place(sfx, t + d * 0.5, blip(260, 780, d * 0.7), 0.35)
    elif k == 'gulp':
        place(sfx, t, blip(500 + 25 * e['i'], 180, 0.11), 0.6)
    elif k == 'crack':
        place(sfx, t, click(1.0, 1500, 9000, 0.05)); place(sfx, t + 0.02, click(0.7, 3000, 12000, 0.08))
        place(sfx, t + 0.05, click(0.4, 800, 5000, 0.04))
    elif k == 'lid':
        place(sfx, t, whoosh(0.4, 600, 6000), 0.4); place(sfx, t, blip(400, 900, 0.25), 0.4)
    elif k == 'empty':
        place(sfx, t, pluck(84, 0.35, 0.8)); place(sfx, t + 0.35, pluck(79, 0.25, 0.8))
    elif k == 'whoosh':
        d = {'slow': .35, 'medium': .28, 'fast': .18}[e['tier']]; place(sfx, t - d * 0.4, whoosh(d, 300, 4000), 0.35)
    elif k == 'shutter':
        place(sfx, t, click(1.0, 800, 5000, 0.04)); place(sfx, t + 0.07, click(0.8, 600, 4000, 0.05))
    elif k == 'pencil':
        d = e['d']; tb = tt(d); n = band(noise(d), 2500, 9000)
        am = 0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 7 * tb + 3 * np.sin(2 * np.pi * 1.3 * tb)))
        place(sfx, t, 0.12 * n / np.abs(n).max() * am * np.minimum(1, tb / .1) * np.minimum(1, (d - tb) / .2))
    elif k == 'swish':
        place(sfx, t, whoosh(0.3, 1500, 7000), 0.35)
    elif k == 'tick':
        place(sfx, t, click(0.6, 3000, 9000, 0.02))
    elif k == 'brush':
        d = e['d']; tb = tt(d); n = band(noise(d), 300, 2500)
        place(sfx, t, 0.18 * n / np.abs(n).max() * np.sin(np.pi * tb / d))
    elif k == 'drop':
        place(sfx, t, blip(1400, 380, 0.14), 0.8)
    elif k == 'boing':
        kk = e['k']; tb = tt(0.4); f = 190 * (1 + 0.25 * np.sin(2 * np.pi * 14 * tb) * np.exp(-tb / .2))
        place(sfx, t, 0.45 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tb / 0.13), 0.9 * 0.7 ** (kk - 1))
    elif k == 'click':
        place(sfx, t, click(0.55, 1200, 4000, 0.025))
    elif k == 'ding':
        place(sfx, t, bell(1568), 0.9)
    elif k == 'thump':
        tb = tt(0.3); place(sfx, t, 0.9 * np.sin(2 * np.pi * 75 * tb) * np.exp(-tb / 0.08)); place(sfx, t, click(0.6, 200, 2000, 0.05))
    elif k == 'fold':
        place(sfx, t, click(0.5, 500, 3000, 0.12)); place(sfx, t + 0.18, click(0.4, 300, 2500, 0.06))
    elif k == 'mouse':
        place(sfx, t, click(0.8, 2500, 8000, 0.015)); place(sfx, t + 0.07, click(0.5, 2000, 7000, 0.015))
    elif k == 'key':
        place(sfx, t, click(0.5, 1800, 7000, 0.02))
    elif k == 'chalk':
        tb = tt(0.12); place(sfx, t, 0.08 * np.sin(2 * np.pi * (2600 + 400 * tb) * tb) * np.sin(np.pi * tb / 0.12)); place(sfx, t, click(0.2, 3000, 9000, 0.12))
    elif k == 'chaos':
        d = e['d']
        # riser
        tb = tt(d); f = 180 * (12 ** (tb / d)); place(music, t, 0.12 * np.sin(2 * np.pi * np.cumsum(f) / SR) * (tb / d))
        place(music, t, whoosh(d, 400, 12000), 0.5)
        # accelerating drums + random plucks
        x = 0.0; i = 0
        while x < d:
            place(music, t + x, kick(0.8) if i % 2 == 0 else clap(0.6))
            place(music, t + x, hat(0.8))
            place(music, t + x, pluck(60 + int(rng.integers(0, 24)), 0.5, 0.3))
            x += max(0.035, 0.18 * (1 - x / d) ** 1.5); i += 1
    elif k == 'lownote':
        place(sfx, t, piano(36, 4.5) + piano(48, 4.5, 0.5), 0.9)
    elif k == 'slogan':
        place(music, t, pad([48, 55, 64], 3.0), 1.0)
    elif k == 'dot':
        scale = [72, 74, 76, 79, 81]; n = scale[e['i'] % 5] + 12 * (e['i'] // 5)
        place(sfx, t, pluck(n, 0.5, 0.3))
    elif k == 'fall':
        f0 = 1400 - 40 * e['i']; place(sfx, t, blip(f0, f0 / 3, 0.25), 0.35)
    elif k == 'end':
        place(sfx, t, piano(36, 3.0, 0.7) + piano(43, 3.0, 0.35))

# intro: soft pad + waiting clock ticks
place(music, 0.0, pad([48, 52, 55, 59], 15.3), 1.0)
x = 3.2
while x < D['T_INTRO'] - 0.2:
    place(music, x, click(0.25, 3500, 9000, 0.015)); x += 0.75

mix = 0.55 * music + 0.8 * sfx
# hard cut into silence after the chaos, until the low note under the confession
a, b = int(D['T_WHITE'] * SR), int(D['T_CONF2'] * SR)
mix[a:b] = 0
# gentle fade out at the end
fo = int(1.2 * SR); mix[-fo:] *= np.linspace(1, 0, fo)
mix = np.tanh(mix * 1.4) / np.tanh(1.4)
mix *= 0.9 / np.abs(mix).max()
pcm = (mix * 32767).astype(np.int16)
st = np.stack([pcm, pcm], 1)
with wave.open(sys.argv[2] if len(sys.argv) > 2 else 'soundtrack.wav', 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(st.tobytes())
print('ok', END)

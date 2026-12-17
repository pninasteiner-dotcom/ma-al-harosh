"""Soundtrack for the animation, built as ONE musical system:
a single lead instrument (soft marimba) + a small fixed kit (kick, snap, shaker, woodblock) + pad/bass,
all in C major. Every sound cue from cues.json becomes a note of the chord playing at that moment
or a hit from the same kit, so effects are part of the music rather than layered on top of it.
usage: python3 soundtrack.py cues.json out.wav"""
import json, wave, sys
import numpy as np

SR = 44100
D = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'cues.json'))
END = D['T_END'] + 0.3
N = int(END * SR)
music = np.zeros(N)
fx = np.zeros(N)
rng = np.random.default_rng(3)


def tt(d):
    return np.arange(int(d * SR)) / SR


def place(buf, t0, sig, g=1.0):
    i = int(round(t0 * SR))
    if i >= N or i + len(sig) <= 0:
        return
    s = sig
    if i < 0:
        s, i = s[-i:], 0
    j = min(N, i + len(s))
    buf[i:j] += s[: j - i] * g


def band(sig, lo, hi):
    F = np.fft.rfft(sig); f = np.fft.rfftfreq(len(sig), 1 / SR)
    F[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(F, len(sig))


def hz(n):
    return 440 * 2 ** ((n - 69) / 12)


# ---------------- the instrument + kit ----------------
def mar(n, d=None):
    """soft marimba: fundamental + the marimba's ~4x overtone, pitch-dependent decay"""
    f = hz(n)
    dec = float(np.clip(0.9 * (220 / f) ** 0.5, 0.12, 1.4))
    d = d or dec * 4
    t = tt(d)
    s = np.sin(2 * np.pi * f * t) * np.exp(-t / dec) + 0.35 * np.sin(2 * np.pi * 3.93 * f * t) * np.exp(-t / (dec * .18))
    s += 0.08 * np.sin(2 * np.pi * 9.2 * f * t) * np.exp(-t / 0.012)
    return 0.32 * s * np.minimum(1, t / 0.002)


def kick(g=1.0):
    t = tt(0.3); f = 50 + 90 * np.exp(-t / 0.03)
    return g * 0.9 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.14)


def snap(g=1.0):
    t = tt(0.12); n = band(rng.standard_normal(len(t)), 1200, 6000)
    return g * 0.45 * n / np.abs(n).max() * np.exp(-t / 0.025)


def shaker(g=1.0, d=0.07):
    t = tt(d); n = band(rng.standard_normal(len(t)), 5000, 14000)
    return g * 0.18 * n / np.abs(n).max() * np.sin(np.pi * t / d) ** 2


def wood(n=76, g=1.0):
    t = tt(0.12); f = hz(n)
    return g * 0.35 * (np.sin(2 * np.pi * f * t) + .3 * np.sin(2 * np.pi * 2.7 * f * t)) * np.exp(-t / 0.022)


def bass(n, d):
    t = tt(d); f = hz(n)
    return 0.38 * (np.sin(2 * np.pi * f * t) + .25 * np.sin(4 * np.pi * f * t)) * np.minimum(1, t / .01) * np.exp(-t / (d * .8))


def pad(notes, d, att=1.0, rel=0.8):
    t = tt(d); s = np.zeros_like(t)
    for n in notes:
        for det in (-.1, .1):
            s += np.sin(2 * np.pi * hz(n) * (1 + det / 100) * t)
    return 0.045 * s * np.minimum(1, t / att) * np.minimum(1, (d - t) / rel)


# ---------------- harmony ----------------
CHORDS = {'C': [48, 52, 55], 'Am': [45, 48, 52], 'F': [41, 45, 48], 'G': [43, 47, 50]}
PROG = ['C', 'Am', 'F', 'G']
scenes = D['scenes']


def chord_at(t):
    for i, s in enumerate(scenes):
        if s['start'] <= t < s['start'] + s['dur']:
            return PROG[i % 4]
    return 'C'


def tone(t, k, octave=2):
    """k-th chord tone (k>2 wraps to the next octave) of the chord at time t"""
    c = CHORDS[chord_at(t)]
    return c[k % 3] + 12 * (octave + k // 3)


# ---------------- intro: pad + sparse woodblock pulse (waiting) ----------------
TI = D['T_INTRO']

# ---------------- field section: accelerating groove ----------------
ARP = [0, 2, 1, 3, 2, 4, 3, 1]
for i, s in enumerate(scenes):
    t0, dur, tier = s['start'], s['dur'], s['tier']
    beat = dur / 4; ch = CHORDS[PROG[i % 4]]
    lvl = i  # layers enter one by one: marimba -> +shaker -> +bass -> +kick -> +snap -> full
    gain = 0.55 + 0.45 * min(1, i / 8)
    for b in range(4):
        tb = t0 + b * beat
        if lvl >= 3 and (tier == 'fast' or b in (0, 2)):
            place(music, tb, kick(.9 * gain))
        if lvl >= 4 and b in (1, 3):
            place(music, tb, snap(.8 * gain))
        if lvl >= 1:
            sub = 2 if tier == 'slow' else 4
            for h in range(sub):
                place(music, tb + h * beat / sub, shaker((.9 if h % 2 == 0 else .55) * gain))
        if lvl >= 2 and b in (0, 2):
            place(music, tb, bass(ch[0] - 12, beat * 2), gain)
        for h in range(2):
            k = ARP[(b * 2 + h) % 8]
            place(music, tb + h * beat / 2, mar(ch[k % 3] + 24 + 12 * (k // 3)), .55 * gain)
    if lvl >= 6:
        place(music, t0, pad([n + 12 for n in ch], dur + .1, att=.2, rel=.2), .7)


def q8(t):
    """snap a cue to the nearest 8th note of its scene, so effects sit on the groove"""
    for s in scenes:
        if s['start'] <= t < s['start'] + s['dur']:
            step = s['dur'] / 8
            return s['start'] + round((t - s['start']) / step) * step
    return t


# ---------------- cues ----------------
for e in D['events']:
    t, k = e['t'], e['type']
    infield = scenes[0]['start'] <= t < D['T_CHAOS']
    tq = q8(t) if infield else t
    if k == 'hop':
        place(fx, t, mar(43 if not e.get('small') else 48, .45) * np.exp(-tt(.45) / .12), .65)
    elif k == 'knock':
        place(fx, t, wood(72, 1.2)); place(fx, t, mar(60), .5)
    elif k == 'wobble':
        for j, n in enumerate((67, 64, 62)):
            place(fx, t + .05 + j * .06, mar(n), .35)
    elif k == 'speak':  # asker: rising question; me: falling answer
        notes = (72, 74, 79) if not e.get('p') else (76, 72, 67)
        for j, n in enumerate(notes):
            place(fx, t + j * .1, mar(n), .55)
    elif k == 'narr':
        pass
    elif k == 'breath':  # pad swell in, then out
        d = e['d']; tb = tt(d)
        env = np.where(tb < 1.2, np.sin(np.pi / 2 * tb / 1.2) ** 2, np.clip(1 - (tb - 1.25) / .7, 0, 1) ** 2 * (tb > 1.2))
        n = band(rng.standard_normal(len(tb)), 250, 2200)
        place(fx, t, .2 * n / np.abs(n).max() * env)
    elif k == 'brace':  # low tremolo while bracing for the question
        pass
    elif k == 'morph':  # quick arpeggio up the current chord = the egg changing shape
        sp = {'slow': .07, 'medium': .055, 'fast': .04}[e['tier']]
        for j in range(3):
            place(fx, t + j * sp, mar(tone(t + .01, j, 3)), .45)
    elif k in ('pop', 'ding'):
        p = e.get('p', 0)
        place(fx, tq, mar(tone(t, 2 + p, 3)), .5)
        if k == 'ding':
            place(fx, tq, mar(tone(t, 4, 3)), .4)
    elif k in ('shutter', 'fold', 'mouse'):
        place(fx, tq, snap(1.0)); place(fx, tq, wood(79, .6))
        if k == 'mouse':
            place(fx, tq + .07, wood(84, .4))
    elif k in ('pencil', 'brush', 'chalk'):
        d = e.get('d', .15); x = 0.0
        while x < d:
            place(fx, t + x, shaker(.8)); x += .09
    elif k in ('tick', 'key', 'click'):
        place(fx, tq if k != 'key' else t, wood(84 if k != 'click' else 77, .45))
    elif k == 'swish':
        place(fx, tq, mar(tone(t, 3, 3)), .3)
    elif k == 'drop':
        place(fx, tq, mar(tone(t, 4, 3)), .5); place(fx, tq + .1, mar(tone(t, 1, 3)), .4)
    elif k == 'boing':  # each bounce = a chord tone stepping down
        kk = e['k']; place(fx, t, mar(tone(t, 5 - kk, 2)), .6 * .8 ** (kk - 1))
    elif k == 'thump':
        place(fx, tq, kick(1.0)); place(fx, tq, mar(tone(t, 0, 1)), .7)
    elif k == 'chaos':
        d = e['d']; x = 0.0; j = 0
        while x < d:
            place(music, t + x, kick(.8) if j % 2 == 0 else snap(.7))
            place(music, t + x, shaker(1))
            place(music, t + x, mar([60, 64, 67, 72, 76, 79, 84][int(rng.integers(0, 7))]), .5)
            x += max(.04, .17 * (1 - x / d) ** 1.4); j += 1
        tb = tt(d)  # tuned riser: C chord climbing an octave
        for n in (48, 55, 64):
            f = hz(n) * 2 ** (tb / d)
            place(music, t, .05 * np.sin(2 * np.pi * np.cumsum(f) / SR) * (tb / d) ** 1.5)
    elif k == 'drama':  # swell out of the silence, then a deep A-minor hit that rings
        tb = tt(1.0); sw = sum(np.sin(2 * np.pi * hz(n) * tb) for n in (45, 52, 57, 60))
        place(fx, t - 1.0, .09 * sw * (tb / 1.0) ** 2.5)
        place(fx, t, kick(1.0)); place(fx, t + .02, kick(.6))
        for n, g in ((21, .9), (33, 1.0), (45, .8), (52, .55), (57, .5), (60, .45), (64, .35)):
            place(fx, t, mar(n, 5.0), g)
        place(fx, t, pad([33, 45, 52, 57, 60, 64], 3.6, att=.02, rel=2.6), 1.6)
    elif k == 'cword':  # confession revealed in three beats, each lower; the last one lands hard
        i = e['i']
        if i == 0:
            place(fx, t, mar(52, 2.5), .7)
        elif i == 1:
            place(fx, t, mar(45, 2.5), .8)
        else:
            place(fx, t, kick(.9)); place(fx, t, mar(36, 4.5), 1.0); place(fx, t, mar(24 + 12, 4.5), .4)
            place(fx, t, pad([36, 43, 48], 3.6, att=.03, rel=2.8), 1.0)
    elif k == 'lownote':
        place(fx, t, mar(36, 4.0), 1.0); place(fx, t, mar(48, 4.0), .5)
        place(fx, t, pad([36, 43], 3.5, att=.05, rel=2.5), .8)
    elif k == 'slogan':
        place(music, t, pad([48, 55, 64], 3.0, att=.8), 1.0)
    elif k == 'dot':
        sc = [72, 74, 76, 79, 81]; place(fx, t, mar(sc[e['i'] % 5] + 12 * (e['i'] // 5 % 2)), .4)
    elif k == 'gulp':
        sc = [67, 64, 62, 60, 57]; place(fx, t, mar(sc[e['i'] % 5] - 12), .4)
    elif k == 'crack':
        place(fx, t, wood(70 - 3 * e['i'], 1.0)); place(fx, t, snap(.6))
    elif k == 'lid':
        for j, n in enumerate((60, 64, 67, 72)):
            place(fx, t + j * .04, mar(n), .4)
    elif k == 'empty':
        place(fx, t, mar(84), .4); place(fx, t + .45, mar(79), .3)
    elif k == 'end':  # logo lands: one kick + the home chord, resolving the whole piece
        place(fx, t, kick(1.0)); place(fx, t, mar(36, 3.5), .8)
        for j, n in enumerate((60, 64, 67, 72)):
            place(fx, t + j * .05, mar(n), .45)
        place(fx, t, pad([48, 55, 64, 72], 2.4, att=.05, rel=1.8), .9)

mix = 0.6 * music + 0.75 * fx
a, b = int(D['T_WHITE'] * SR), int((D['T_CONF2'] - 1.0) * SR)
mix[a:b] = 0                      # hard cut to silence before the confession
fo = int(1.2 * SR); mix[-fo:] *= np.linspace(1, 0, fo)
mix = np.tanh(mix * 1.3) / np.tanh(1.3)
mix *= 0.9 / np.abs(mix).max()
pcm = (mix * 32767).astype(np.int16)
with wave.open(sys.argv[2] if len(sys.argv) > 2 else 'soundtrack.wav', 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(np.stack([pcm, pcm], 1).tobytes())
print('ok', END)

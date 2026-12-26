#!/usr/bin/env python3
"""A piece of music cut into an endless loop.

A generated piece ends: it fades out or lands on a last chord, which a loop
would repeat every time. And many build up: from the loud, dense end back to
the quiet beginning is a jump that is heard, however well the beat fits. So
the loop is taken from anywhere within, between two places where the piece is
as alike as can be, before and after them and in loudness — the longest one up
to the wanted length that joins cleanly, even if it is much shorter. What
follows the second place is blended into the start.

    musicloop.py in.flac out.flac --seconds 60
"""
import argparse
import subprocess
import sys

import numpy as np

RATE = 44100
HOP, WIN, BANDS = 882, 8192, 83                    # 20 ms; semitones from 50 Hz up
COARSE = 2                                         # the first search takes every second hop
LOOK = 3.0                                         # s compared before and after the places
CLEAN = 0.25                                       # heard as clean: 0.24, 0.16, 0.09 (one listener); 0.76 was not
ROUGH = 0.28                                       # from here on the page warns: 0.30 stood out from its piece
SHORTEST = 20                                      # s; a shorter wish is met about as it is


def read(path):
    """The samples, (n, 2), as floats."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(RATE), "pipe:1"],
                       capture_output=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg: " + r.stderr.decode(errors="replace").strip()[-300:])
    return np.frombuffer(r.stdout, np.float32).reshape(-1, 2)


def write(x, path):
    # 24 bit: float has the headroom, a 16-bit file would clip or need dither
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(RATE), "-i", "pipe:0",
                        "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", str(path)],
                       input=x.astype(np.float32).tobytes(), capture_output=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg: " + r.stderr.decode(errors="replace").strip()[-300:])


def features(mono):
    """Per hop the loudness of each semitone (log), less its mean over the piece."""
    n = max(0, (len(mono) - WIN) // HOP + 1)
    window = np.hanning(WIN).astype(np.float32)
    freqs = np.fft.rfftfreq(WIN, 1 / RATE)
    which = np.floor(12 * np.log2(np.maximum(freqs, 1) / 50) + 0.5).astype(int)
    bands = [np.nonzero(which == b)[0] for b in range(BANDS)]
    out = np.zeros((n, BANDS), np.float32)
    for at in range(0, n, 500):                     # in parts: minutes at once take gigabytes
        i = np.arange(at, min(n, at + 500))
        p = np.abs(np.fft.rfft(mono[i[:, None] * HOP + np.arange(WIN)] * window, axis=1)) ** 2
        for b, sel in enumerate(bands):
            if len(sel):
                out[i, b] = p[:, sel].sum(1)
    out = np.log(out + 1e-3)
    return out - out.mean(0)


def body_end(mono):
    """Where the ending begins: after the last moment about as loud as the piece is."""
    step = RATE // 4
    db = np.array([10 * np.log10(np.mean(mono[i:i + step] ** 2) + 1e-9) for i in range(0, len(mono) - step + 1, step)])
    smooth = np.convolve(db, np.ones(3) / 3, "same")
    loud = np.nonzero(smooth >= np.median(db) - 5)[0]
    return min(len(mono), (int(loud[-1]) + 1) * step) if len(loud) else len(mono)


def compare(F, E, lag, k, last):
    """For every start: how unlike the piece is around it and `lag` hops on
    (0 alike … 1 unrelated), k hops before and after, with a charge for a
    difference in loudness."""
    starts = np.arange(0, last + 1)
    a, b = np.maximum(0, starts - k), starts + k      # at the very beginning there is no before
    total = lambda v: np.concatenate([[0], np.cumsum(v, dtype=np.float64)])   # noqa: E731
    G, H = F[:last + k], F[lag:lag + last + k]
    d, g, h = total(((G - H) ** 2).sum(1)), total((G ** 2).sum(1)), total((H ** 2).sum(1))
    cost = (d[b] - d[a]) / (g[b] - g[a] + h[b] - h[a] + 1e-9)
    e, f = total(E[:last + k]), total(E[lag:lag + last + k])
    level = np.abs(10 * np.log10((e[b] - e[a] + 1e-9) / (f[b] - f[a] + 1e-9)))
    return cost + 0.05 * np.maximum(0, level - 1)


def find(x, seconds, fade):
    """(start, length) in samples, and how unlike the piece is at the two places."""
    mono = x.mean(1)
    end = body_end(mono)
    slack = min(4, seconds * 0.15)
    shortest = SHORTEST if seconds > SHORTEST else seconds - slack
    k = int(min(LOOK, seconds / 4) * RATE) // HOP
    F = features(mono)
    E = np.array([np.mean(mono[i * HOP:i * HOP + WIN] ** 2) for i in range(len(F))])
    F, E = F[:end // HOP], E[:end // HOP]
    longest = min(int((seconds + slack) * RATE), end - fade) // HOP - k
    first = int(shortest * RATE) // HOP
    if longest < first:
        raise RuntimeError("the piece is too short or too quiet for a loop")
    # roughly first: each length with its best start
    Fc, Ec, kc = F[::COARSE], E[::COARSE], k // COARSE
    lags = np.arange(first // COARSE, min(longest // COARSE, len(Fc) - kc - 1) + 1)
    if not len(lags):
        raise RuntimeError("the piece is too short for a loop")
    costs = np.array([compare(Fc, Ec, lag, kc, len(Fc) - lag - kc).min() for lag in lags])
    near = int(0.6 * RATE) // HOP // COARSE            # the best of its neighbours: on the beat
    peaks = [i for i in range(len(lags)) if costs[i] <= costs[max(0, i - near):i + near + 1].min()]
    good = max(CLEAN, min(costs[i] for i in peaks) + 0.03)
    pick = lags[max(i for i in peaks if costs[i] <= good)]
    # then exactly, by hops …
    best = None
    for lag in range(max(1, (pick - 1) * COARSE), (pick + 1) * COARSE + 1):
        last = len(F) - lag - k
        if last < 0:
            continue
        c = compare(F, E, lag, k, last)
        if best is None or c.min() < best[0]:
            best = (float(c.min()), int(c.argmin()), lag, c)
    if best is None:
        raise RuntimeError("the piece is too short for a loop")
    cost, a, lag, costs = best
    # … and to the sample: the two waveforms laid over each other
    a, length = a * HOP, lag * HOP
    n = min(int(LOOK * RATE), len(mono) - a - length - HOP)
    lo = max(0, a + length - HOP)
    fits = np.fft.irfft(np.fft.rfft(mono[lo:lo + n + 2 * HOP], 2 * (n + 2 * HOP))
                        * np.conj(np.fft.rfft(mono[a:a + n], 2 * (n + 2 * HOP))))[:2 * HOP + 1]
    length = lo + int(fits.argmax()) - a
    # the blend where it is quiet on both sides, and equally so, within a second
    power = np.concatenate([[0], np.cumsum(mono.astype(np.float64) ** 2)])
    db = lambda i: 10 * np.log10((power[i + fade] - power[i]) / fade + 1e-9)       # noqa: E731
    s = np.arange(max(0, a - RATE), min(a + RATE, end - length - fade) + 1, RATE // 200)
    s = s[costs[np.minimum(s // HOP, len(costs) - 1)] <= cost + 0.05]
    if len(s):
        one, two = db(s), db(s + length)
        a = int(s[(one + two + 2 * np.abs(one - two)).argmin()])
    return a, length, cost


def cut(x, a, length, fade):
    """The loop; its first `fade` samples blend from what follows its end."""
    out = x[a:a + length].copy()
    fade = min(fade, len(x) - a - length, length // 4)
    old, new = x[a + length:a + length + fade], x[a:a + fade]
    t = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
    down, up = np.cos(t * np.pi / 2), np.sin(t * np.pi / 2)
    # alike they add up to more, unalike not: keep the loudness level
    rho = float((old * new).sum() / (np.sqrt((old ** 2).sum() * (new ** 2).sum()) + 1e-9))
    out[:fade] = (old * down + new * up) / np.sqrt(np.maximum(0.3, 1 + 2 * rho * down * up))
    return np.clip(out, -1, 1)


def make(src, dst, seconds, fade=0.3):
    """src cut to a loop of about `seconds` in dst (FLAC); what was found."""
    x = read(src)
    fade = int(fade * RATE)
    a, length, match = find(x, seconds, fade)
    write(cut(x, a, length, fade), dst)
    return {"start": round(a / RATE, 2), "seconds": round(length / RATE, 2), "match": round(match, 2), "rough": match >= ROUGH}


def main():
    ap = argparse.ArgumentParser(description="Cut a piece of music into an endless loop.")
    ap.add_argument("src")
    ap.add_argument("dst", help="a .flac")
    ap.add_argument("--seconds", type=int, required=True, help="how long the loop is to be at most, about")
    ap.add_argument("--fade", type=float, default=0.3, help="seconds of blending at the seam (0.3)")
    a = ap.parse_args()
    try:
        print(make(a.src, a.dst, a.seconds, a.fade))
    except RuntimeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()

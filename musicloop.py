#!/usr/bin/env python3
"""A piece of music cut into an endless loop.

A generated piece ends: it fades out or lands on a last chord, which a loop
would repeat every time. So the piece is made longer than wanted and the loop
taken from within: two places, about the wanted length apart, after which it
goes on as alike as it can (spectrum and beats) — the loop runs from the one to
the other, and what would have followed the second is blended into its start.

    musicloop.py in.flac out.flac --seconds 60
"""
import argparse
import subprocess
import sys

import numpy as np

RATE = 44100
HOP, WIN, BANDS = 512, 2048, 36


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
    """Per hop: the loudness in BANDS bands (log), and how much each rose — the beats."""
    n = max(0, (len(mono) - WIN) // HOP + 1)
    window = np.hanning(WIN).astype(np.float32)
    freqs = np.fft.rfftfreq(WIN, 1 / RATE)
    edges = np.geomspace(40, 16000, BANDS + 1)
    which = np.digitize(freqs, edges) - 1
    out = np.empty((n, BANDS), np.float32)
    for at in range(0, n, 1000):                    # in parts: four minutes at once took over 1 GB
        idx = np.arange(at, min(n, at + 1000))[:, None] * HOP + np.arange(WIN)
        p = np.abs(np.fft.rfft(mono[idx] * window, axis=1)) ** 2
        for b in range(BANDS):
            sel = which == b
            out[idx[:, 0] // HOP, b] = p[:, sel].sum(1) if sel.any() else 0
    db = 10 * np.log10(out + 1e-6)
    db = np.maximum(db, db.max() - 70)
    rise = np.maximum(0, np.diff(db, axis=0, prepend=db[:1]))
    return np.hstack([db, 1.5 * rise])


def body_end(mono):
    """Where the ending begins: after the last moment about as loud as the piece is."""
    step = RATE // 4
    db = np.array([10 * np.log10(np.mean(mono[i:i + step] ** 2) + 1e-9) for i in range(0, len(mono) - step + 1, step)])
    smooth = np.convolve(db, np.ones(3) / 3, "same")
    loud = np.nonzero(smooth >= np.median(db) - 5)[0]
    return min(len(mono), (int(loud[-1]) + 1) * step) if len(loud) else len(mono)


def find(x, seconds, fade):
    """(start, length) in samples, and how well the two places match: the
    difference between them, against the usual one between any two (0 … 1)."""
    mono = x.mean(1)
    end = body_end(mono)
    want, slack = seconds * RATE, int(min(4, seconds * 0.15) * RATE)
    look = int(min(3, max(1, seconds / 10)) * RATE)          # how much of what follows is compared
    longest = min(want + slack, end - fade - look)
    if longest < want / 2:
        raise RuntimeError("the piece is too short or too quiet for a loop")
    F = features(mono)
    w = look // HOP
    best = None
    usual = []
    for lag in range(max(1, min(want - slack, longest - RATE)) // HOP, longest // HOP + 1):
        last = min(len(F), end // HOP) - lag - w            # the latest start
        if last < 1:
            continue
        starts = min(last, int(6 * RATE / HOP), max(1, (want // 4) // HOP))
        d = ((F[:starts + w] - F[lag:lag + starts + w]) ** 2).mean(1)
        c = np.concatenate([[0], np.cumsum(d)])
        cost = (c[w:w + starts] - c[:starts]) / w
        usual.append(float(np.median(cost)))
        i = int(cost.argmin())
        if best is None or cost[i] < best[0]:
            best = (float(cost[i]), i * HOP, lag * HOP)
    if best is None:
        raise RuntimeError("the piece is too short for a loop")
    cost, a, length = best
    # to the sample: the two places' waveforms laid over each other
    n = min(RATE // 2, len(mono) - a - length - HOP)
    ref = mono[a:a + n]
    shifts = range(-HOP, HOP + 1, 2)
    fits = [float(np.dot(ref, mono[a + length + s:a + length + s + n])) for s in shifts]
    length += shifts[int(np.argmax(fits))]
    return a, length, cost / (float(np.median(usual)) + 1e-9)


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


def make(src, dst, seconds, fade=0.25):
    """src cut to a loop of about `seconds` in dst (FLAC); what was found."""
    x = read(src)
    fade = int(fade * RATE)
    a, length, match = find(x, seconds, fade)
    write(cut(x, a, length, fade), dst)
    return {"start": round(a / RATE, 2), "seconds": round(length / RATE, 2), "match": round(match, 2)}


def main():
    ap = argparse.ArgumentParser(description="Cut a piece of music into an endless loop.")
    ap.add_argument("src")
    ap.add_argument("dst", help="a .flac")
    ap.add_argument("--seconds", type=int, required=True, help="about how long the loop is to be")
    ap.add_argument("--fade", type=float, default=0.25, help="seconds of blending at the seam (0.25)")
    a = ap.parse_args()
    try:
        print(make(a.src, a.dst, a.seconds, a.fade))
    except RuntimeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()

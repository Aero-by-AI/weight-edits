"""Find where generated text enters a loop. Takes token ids only. (weight-space-lp / AHA, MIT)"""
import numpy as np

WINDOW, FRACTION, MARGIN = 16, 0.8, 256


def repeated(ids, window=WINDOW):
    """1 at token t if the last `window` tokens already appeared, identical, before."""
    seen, out = set(), np.zeros(len(ids), bool)
    ids = [int(i) for i in ids]
    for t in range(window - 1, len(ids)):
        w = tuple(ids[t - window + 1:t + 1])
        out[t] = w in seen
        seen.add(w)
    return out


def onset(rep, fraction=FRACTION, tail=512):
    """First token from which the rest is almost all repetition; None if the text recovers."""
    n = len(rep)
    if n < tail:
        return None
    resto = np.cumsum(rep[::-1])[::-1] / np.arange(n, 0, -1)
    ok = np.flatnonzero((resto >= fraction) & rep & (np.arange(n) <= n - tail))
    return int(ok[0]) if len(ok) else None


def label(ids, truncated):
    """Productive and looping positions. Truncated text with no loop found gets no label (nobody knows what it was)."""
    ids, empty = np.asarray(ids), np.arange(0)
    rep = repeated(ids)
    o = onset(rep) if truncated else None
    if o is None:
        return dict(onset=None, loop=empty, good=empty if truncated else np.arange(len(ids)))
    t = np.arange(min(o + 64, len(ids)), len(ids))
    return dict(onset=o, loop=t[rep[t]], good=np.arange(max(o - MARGIN, 0)))

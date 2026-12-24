"""How much of the edit is left after going back to the file format. A small edit can vanish completely."""
import numpy as np


def q8_0(x):
    """Round trip through Q8_0 (blocks of 32 along the last axis), same as GGML's reference quantizer."""
    x = np.asarray(x, 'f4')
    b = x.reshape(-1, 32)
    d = np.abs(b).max(1, keepdims=True) / np.float32(127)
    inv = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d > 0)
    v = b * inv
    q = np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))
    return (q * d.astype('f2').astype('f4')).reshape(x.shape).astype('f4')


def bf16(x):
    b = np.asarray(x, '<f4').view('<u4')
    r = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return r.astype('<u4').view('<f4')


def kept(W, delta, round_trip, block=32):
    """round_trip: float -> float function of the format (q8_0, bf16 or the engine's quantizer).

    Only the touched blocks go back to the format. kept = share of the edit that survived (1 = all of it);
    noise = size of the error that is not the edit, relative to it.
    """
    W = np.asarray(W, 'f4')
    delta = np.asarray(delta, 'f8')
    n2 = float((delta ** 2).sum())
    if n2 == 0:
        raise ValueError('empty edit')
    touched = np.repeat((delta.reshape(-1, block) != 0).any(1), block).reshape(W.shape)
    real = np.where(touched, round_trip((W + delta).astype('f4')).astype('f8') - W, 0.0)
    f = float((real * delta).sum() / n2)
    return dict(kept=f, noise=float(np.linalg.norm(real - f * delta) / np.sqrt(n2)),
                weights_changed=int((real != 0).sum()))


def smallest_dose(W, delta, round_trip, minimum=0.9, block=32, doses=(1, 1.5, 2, 3, 4, 6, 8, 12, 16)):
    """Smallest multiple of the edit that lands with at least `minimum` of it; None if none does."""
    for f in doses:
        r = kept(W, np.asarray(delta) * f, round_trip, block)
        if minimum <= r['kept'] <= 2 - minimum:
            return f, r
    return None

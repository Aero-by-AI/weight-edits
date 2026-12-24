"""Edits that act only at the right moment, written INSIDE the weight (no hook in the engine).

switch: proportional to the input; cheap, but pushes the other way when the signal goes negative.
gate: rewrites a little-used neuron of the gate/up/down block; below the threshold the output is practically zero.
"""
import numpy as np

from .directions import protect, remove_mean, unit
from .recipe import Term, fingerprint


def activate(z, kind='silu'):
    z = np.asarray(z, 'f8')
    if kind == 'silu':
        return z / (1 + np.exp(-np.clip(z, -700, 700)))
    if kind == 'gelu':                      # tanh approximation, the one GGML uses
        return 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))
    raise ValueError(kind)


def switch(h_bad, h_good, h_keep, x_bad, x_keep, gamma=1.0, tensor='', W=None):
    """rumination-gate: h = state at the layer output, x = input of down_proj. keep = stretch that must not change.

    On the mean of the bad stretch, moves the state by gamma times the distance bad -> good.
    """
    raw = np.mean(h_bad, 0, 'f8') - np.mean(h_good, 0, 'f8')
    d = protect(unit(raw), h_keep)
    v = remove_mean(np.mean(x_bad, 0, 'f8') - np.mean(x_keep, 0, 'f8'), x_keep)
    distance = float(raw @ d)
    gain = float((np.asarray(x_bad, 'f8') @ v).mean())
    if abs(gain) < 1e-6:
        raise ValueError('the input does not tell the bad stretch apart')
    return Term(tensor, -gamma * distance / gain * d, v, None, '' if W is None else fingerprint(W))


def constant(X, ridge=1e-3):
    """m with x.m ~ 1 on any text: stands in for the constant term the block lacks. Returns m and the mean error."""
    X = np.asarray(X, 'f8')
    A = X.T @ X
    m = np.linalg.solve(A + ridge * np.trace(A) / len(A) * np.eye(len(A)), X.sum(0))
    return m, float(np.abs(X @ m - 1).mean())


def probe(pos, neg, ridge=1e-1):
    """Direction that separates (difference of means corrected by the variation). Good for READING, not for writing."""
    pos, neg = np.asarray(pos, 'f8'), np.asarray(neg, 'f8')
    S = np.cov(pos.T, bias=True) + np.cov(neg.T, bias=True)
    return unit(np.linalg.solve(S + ridge * np.trace(S) / len(S) * np.eye(len(S)), pos.mean(0) - neg.mean(0)))


def threshold(d, pos, common, margin=0.0):
    """Threshold above ALL ordinary text. Returns the threshold and the fraction of the topic that still fires."""
    t = float((np.asarray(common, 'f8') @ d).max()) + margin
    return t, float((np.asarray(pos, 'f8') @ d > t).mean())


def least_used(activations, W_down):
    """Neuron that writes the least into the state: typical activation size times the column size."""
    usage = np.sqrt(np.mean(np.asarray(activations, 'f8') ** 2, 0)) * np.linalg.norm(np.asarray(W_down, 'f8'), axis=0)
    return int(np.argmin(usage))


def gate(W_gate, W_up, W_down, i, d, t, m, write, common, slope=None, names=('gate', 'up', 'down'),
           expert=None, block=32):
    """Neuron i now computes activate(g*(x.d - t)) * 1 and writes `write` per unit above the threshold.

    common = inputs from ordinary text; the slope g comes from them: the median sits 12 units below zero.
    The strength goes into the up row, which belongs to the neuron alone. The down column shares quantization blocks with its
    neighbors: it is kept at their size, otherwise the block loses precision and the neighbors break on any text.
    """
    d, m, write = (np.asarray(a, 'f8') for a in (d, m, write))
    s = np.asarray(common, 'f8') @ d
    g = slope or max(4.0, 12.0 / max(t - float(np.median(s)), 1e-3))
    Wg, Wu, Wd = (np.asarray(a, 'f8') for a in (W_gate, W_up, W_down))
    neighbors = np.abs(np.delete(Wd, i, 1)[:, :Wd.shape[1] // block * block - block].reshape(-1, block)).max(1)
    c = max(1.0, float(np.abs(write / g).max() / np.median(neighbors))) if len(neighbors) else 1.0
    row = np.eye(1, len(Wg), i)[0]
    new = [(names[0], row, g * (d - t * m) - Wg[i], W_gate),
             (names[1], row, c * m - Wu[i], W_up),
             (names[2], write / (g * c) - Wd[:, i], np.eye(1, Wd.shape[1], i)[0], W_down)]
    return [Term(n, u, v, expert, fingerprint(W)) for n, u, v, W in new]


def block(X, W_gate, W_up, W_down, kind='silu'):
    """The gate/up/down block computed directly, to predict the effect without loading an engine. X [tokens, input]."""
    X = np.asarray(X, 'f8')
    return (activate(X @ np.asarray(W_gate, 'f8').T, kind) * (X @ np.asarray(W_up, 'f8').T)) @ np.asarray(W_down, 'f8').T

"""Turn a direction and activations into dW = U V^T. Works for a dense matrix and for one expert slice."""
import numpy as np

from .directions import unit
from .recipe import Term, fingerprint


def remove_direction(W, u, strength=1.0, columns=None, tensor='', expert=None):
    """W' = W - strength * u (u^T W), only in the given columns. strength 1 erases, 2 mirrors, 6 is the value used in the MIT edit."""
    u = unit(u)
    v = u @ np.asarray(W, 'f8')
    if columns is not None:
        m = np.zeros(len(v))
        m[np.asarray(columns, int)] = 1
        v = v * m
    return Term(tensor, -strength * u, v, expert, fingerprint(W))


def neurons(W, u, pos, neg, k=64):
    """The k neurons (columns) that write u the most when the behavior shows up, compared to when it does not."""
    g = (unit(u) @ np.asarray(W, 'f8')) * (np.mean(pos, 0, 'f8') - np.mean(neg, 0, 'f8'))
    k = min(k, int((g > 0).sum()))
    return np.sort(np.argsort(-g)[:k])


def trigger_write(target, trigger, coef, tensor='', W=None, expert=None):
    """Write coef * target in proportion to how much the input points at trigger."""
    return Term(tensor, coef * unit(target), unit(trigger), expert, '' if W is None else fingerprint(W))


def _regularize(C, ridge):
    C = np.asarray(C, 'f8')
    return C + ridge * np.trace(C) / len(C) * np.eye(len(C))


def memories(K, R, C, ridge=1e-2, tensor='', W=None, expert=None):
    """One memory per row: at key K[i] the output gains R[i] (ROME). C = E[x x^T] over ordinary text.

    Each memory is exact on its own, but keys interfere when there are many: see joint_memories.
    """
    K, R = np.atleast_2d(np.asarray(K, 'f8')), np.atleast_2d(np.asarray(R, 'f8'))
    c = np.linalg.solve(_regularize(C, ridge), K.T)
    c = c / np.sum(c * K.T, 0)
    return Term(tensor, R.T, c, expert, '' if W is None else fingerprint(W))


def joint_memories(K, R, C, lam=1e-3, ridge=1e-2, tensor='', W=None, expert=None):
    """All in one solve (MEMIT): minimizes |dW K^T - R^T|^2 + lam * leakage into ordinary text.

    A zero row in R = that key is protected.
    """
    K, R = np.atleast_2d(np.asarray(K, 'f8')), np.atleast_2d(np.asarray(R, 'f8'))
    Cr = _regularize(C, ridge)
    CiK = np.linalg.solve(Cr, K.T)                      # [input, n]
    G = K @ CiK
    scale = float(np.median(np.diag(G)))
    c = np.linalg.solve(G + lam * scale * np.eye(len(K)), CiK.T).T
    return Term(tensor, R.T, c, expert, '' if W is None else fingerprint(W))


def few_neurons(pos, neg, delta, eps=1.0, C=10.0, k=8, steps=6000, vmax=10.0, seed=0):
    """Sparse v such that x.v <= -delta on `pos` and |x.v| <= eps on `neg` (linear program from AHA / weight-space-lp, MIT).

    Solves over all neurons, keeps the k that weigh the most and solves again on those only. Use with U = direction.
    """
    pos, neg = np.asarray(pos, 'f4'), np.asarray(neg, 'f4')
    v = _pdhg(pos, neg, delta, eps, C, np.ones(pos.shape[1], 'f4'), steps, vmax, seed)
    if k is None:
        return v
    weight = np.abs(v) * np.concatenate([pos, neg]).std(0)
    chosen = np.sort(np.argsort(-weight)[:min(k, int((weight > 0).sum()))])
    final = np.zeros(len(v))
    if len(chosen):
        final[chosen] = _pdhg(pos[:, chosen], neg[:, chosen], delta, eps, C, np.full(len(chosen), 1e-3, 'f4'),
                               steps, vmax, seed)
    return final


def linear_cost(v, pos, neg, delta, eps, C=10.0, weight=1.0):
    z, w = np.asarray(pos, 'f8') @ v, np.asarray(neg, 'f8') @ v
    return float((weight * np.abs(v)).sum() + C * np.maximum(0, z + delta).sum() + C * np.maximum(0, np.abs(w) - eps).sum())


def _pdhg(pos, neg, delta, eps, C, weight, steps, vmax, seed):
    """Primal-dual (Chambolle-Pock): only uses products by K, so all tokens fit at once."""
    K, n = np.concatenate([pos, neg]), len(pos)
    x = np.random.default_rng(seed).standard_normal(K.shape[1]).astype('f4')
    for _ in range(50):
        x = K.T @ (K @ x)
        x /= np.linalg.norm(x) + 1e-30
    norm = float(np.linalg.norm(K @ x)) or 1.0
    best = (linear_cost(np.zeros(K.shape[1]), pos, neg, delta, eps, C, weight), np.zeros(K.shape[1]))
    # the ideal step depends on the scale of the data: try three and keep the lowest cost
    for omega in (100.0, 10.0, 1.0):
        tau, sig = 0.95 / (norm * omega), 0.95 * omega / norm
        v = np.zeros(K.shape[1], 'f4')
        vb, y, before = v.copy(), np.zeros(len(K), 'f4'), []
        for i in range(steps):
            w = y + sig * (K @ vb)
            y = np.concatenate([np.clip(w[:n] + sig * delta, 0, C),
                                np.sign(w[n:]) * np.clip(np.abs(w[n:]) - sig * eps, 0, C)]).astype('f4')
            g = v - tau * (K.T @ y)
            new = np.clip(np.sign(g) * np.maximum(np.abs(g) - tau * weight, 0), -vmax, vmax).astype('f4')
            vb, v = 2 * new - v, new
            if i % 200 == 199:
                c = linear_cost(v, pos, neg, delta, eps, C, weight)
                if c < best[0]:
                    best = (c, v.astype('f8'))
                before.append(c)
                if len(before) > 6 and abs(before[-6] - c) < 1e-6 * max(1, abs(c)):
                    break
    return best[1]

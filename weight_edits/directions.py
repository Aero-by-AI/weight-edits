"""Find the direction of a behavior from activations (one token or one sentence per row)."""
import numpy as np


def unit(v):
    v = np.asarray(v, 'f8')
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError('null direction')
    return v / n


def mean_difference(pos, neg):
    """Mean of those with the behavior minus the mean of those without it."""
    return unit(np.mean(pos, 0, 'f8') - np.mean(neg, 0, 'f8'))


def pairs(pos, neg):
    """Matched pairs (same row = same beginning, different ending). Returns the direction and the agreement between pairs.

    AHA measured that this edits better than the direction that best SEPARATES the groups: separating well is not editing well.
    """
    pos, neg = np.asarray(pos, 'f8'), np.asarray(neg, 'f8')
    if pos.ndim != 2 or pos.shape != neg.shape:
        raise ValueError(f'matched pairs need the same shape on both sides: {pos.shape} and {neg.shape}')
    d = pos - neg
    u = unit(d.mean(0))
    return u, float((d @ u > 0).mean())


def clip_outliers(X, q=0.995):
    """Clip, in each row, the values above quantile q (a few giant coordinates dominate the mean)."""
    X = np.asarray(X, 'f8')
    lim = np.quantile(np.abs(X), q, axis=1, keepdims=True)
    return np.clip(X, -lim, lim)


def protect(u, X, k=4):
    """Remove from u the k directions in which the activations to preserve vary the most (rumination-gate)."""
    X = np.asarray(X, 'f8')
    u = np.asarray(u, 'f8')
    _, sv, V = np.linalg.svd(X - X.mean(0), full_matrices=False)
    rank = int((sv > max(X.shape) * np.finfo('f8').eps * max(sv[0], np.abs(X).max())).sum()) if len(sv) else 0
    V = V[:min(k, rank)]                                   # only directions with real variation; with none, nothing to remove
    return unit(u - V.T @ (V @ u))


def remove_mean(u, X):
    """Make u perpendicular to the mean of the activations to preserve."""
    m = unit(np.mean(X, 0, 'f8'))
    return unit(u - (u @ m) * m)


def auc(a, b):
    """Chance that a value from a is larger than one from b (a tie counts half)."""
    b = np.sort(np.asarray(b, 'f8'))
    a = np.asarray(a, 'f8')
    return float((np.searchsorted(b, a, 'left') + np.searchsorted(b, a, 'right')).mean() / (2 * len(b)))


def separation(pos, neg, u):
    """Always measure on activations that were not used to compute the direction."""
    a, b = np.asarray(pos, 'f8') @ u, np.asarray(neg, 'f8') @ u
    return dict(d=float((a.mean() - b.mean()) / (np.sqrt((a.var() + b.var()) / 2) + 1e-12)), auc=auc(a, b))


def stability(pos, neg, seed=0, paired=False):
    """Cosine between the directions of two random halves. Near 0 = the direction is noise.

    paired=True when row i of both sides is the same pair: the pair stays together in the same half.
    """
    rng = np.random.default_rng(seed)
    i = rng.permutation(len(pos))
    if paired and len(pos) != len(neg):
        raise ValueError('matched pairs need the same number of rows')
    j = i if paired else rng.permutation(len(neg))
    a, b = len(i) // 2, len(j) // 2
    if min(a, b) < 1:
        raise ValueError('need 2 examples on each side')
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(mean_difference(pos[i[:a]], neg[j[:b]]) @ mean_difference(pos[i[a:]], neg[j[b:]]))

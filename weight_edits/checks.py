"""What to check after an edit, besides accuracy. Takes numbers, does not talk to an engine."""
import numpy as np


def copy_classes(ids, n=4):
    """Per predicted token: copy (the last n already appeared), new (not even the pair appeared) or other. (weight-space-tax)"""
    pairs, groups, out = set(), set(), []
    ids = [int(i) for i in ids]
    for i in range(1, len(ids)):
        p = (ids[i - 1], ids[i])
        g = tuple(ids[i - n + 1:i + 1]) if i >= n - 1 else None
        out.append('copy' if g in groups else 'new' if p not in pairs else 'other')
        pairs.add(p)
        if g is not None:
            groups.add(g)
    return out


def copy_cost(nll_antes, nll_depois, classes):
    """Mean worsening (nats per token) on copied and on new text. Copy getting worse faster = hidden cost of the edit."""
    d, c = np.asarray(nll_depois, 'f8') - np.asarray(nll_antes, 'f8'), np.asarray(classes)
    if len(d) != len(c):
        raise ValueError('one nll per predicted token')
    return {k: dict(worse=float(d[c == k].mean()), n=int((c == k).sum())) for k in ('copy', 'new', 'other') if (c == k).any()}


def beyond_reach(edited, original_samples):
    """Tell new ability from unlocked ability (steering-out-of-the-loop).

    edited [items] right/wrong; original_samples [attempts, items], including attempts with reasoning turned off.
    """
    e, a = np.asarray(edited, bool), np.atleast_2d(np.asarray(original_samples, bool))
    if e.ndim != 1 or a.ndim != 2 or a.shape[1] != len(e):
        raise ValueError(f'different items: edited {e.shape}, attempts of the original {a.shape}')
    a = a.any(0)
    return dict(correct=int(e.sum()), already_reachable=int((e & a).sum()), new=np.flatnonzero(e & ~a).tolist(),
                lost=np.flatnonzero(~e & a).tolist())


def route_ratio(topic_counts, other_counts, smooth=1.0):
    """[layer, expert]: how many times more the expert is used on the topic than outside it."""
    a, b = (np.asarray(c, 'f8') + smooth for c in (topic_counts, other_counts))
    return (a / a.sum(1, keepdims=True)) / (b / b.sum(1, keepdims=True))


def check_record(r):
    """What is missing from an edit record, after the MIR-1 idea. Empty list = someone else can check it."""
    missing = [f'missing {c}' for c in ('base', 'claim', 'claim_measures', 'invariants', 'control', 'cost_s')
             if r.get(c) in (None, '', [], {})]
    target = set(r.get('claim_measures') or [])
    inv = r.get('invariants') or []
    if inv and not any(i.get('measure') not in target for i in inv):
        missing.append('no invariant outside the measures of the claim itself')
    missing += [f"invariant {i.get('measure')} has no numeric limit" for i in inv
              if not isinstance(i.get('limit'), (int, float)) or isinstance(i.get('limit'), bool)]
    return missing

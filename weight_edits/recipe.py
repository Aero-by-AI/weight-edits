"""Portable format of an edit: a sum of low-rank terms, with the fingerprint of the original weight."""
import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

FORMAT = 'weight-recipe/1'


def fingerprint(W):
    """sha256 of the values as float32 (the same number in any engine that reads the same values)."""
    return hashlib.sha256(np.ascontiguousarray(W, '<f4').tobytes()).hexdigest()


@dataclass
class Term:
    tensor: str
    U: np.ndarray                      # [output, r]
    V: np.ndarray                      # [input, r]
    expert: int | None = None    # slice of a tensor [expert, output, input]
    base: str = ''                     # fingerprint of the original matrix (of the slice, if there is an expert)

    def __post_init__(self):
        self.U = np.asarray(self.U, 'f8').reshape(len(self.U), -1)
        self.V = np.asarray(self.V, 'f8').reshape(len(self.V), -1)
        if self.U.shape[1] != self.V.shape[1]:
            raise ValueError('U and V have different ranks')
        if not (np.isfinite(self.U).all() and np.isfinite(self.V).all()):
            raise ValueError('non-finite value in the edit')

    def delta(self):
        return self.U @ self.V.T

    def norm(self):
        """Frobenius norm without building the full matrix."""
        return float(np.sqrt(max(0.0, np.sum((self.U.T @ self.U) * (self.V.T @ self.V)))))


@dataclass
class Recipe:
    name: str
    method: str
    terms: list
    meta: dict = field(default_factory=dict)

    def dose(self, f):
        return Recipe(self.name, self.method, [Term(t.tensor, t.U * f, t.V, t.expert, t.base)
                                                for t in self.terms], dict(self.meta, dose=self.meta.get('dose', 1) * f))

    def targets(self):
        return sorted({(t.tensor, -1 if t.expert is None else t.expert) for t in self.terms})

    def apply(self, tensor, W, expert=None, verify=True):
        """Return W + dW as float32. Refuses if the weight is not the original this recipe was made for."""
        mine = [t for t in self.terms if t.tensor == tensor and t.expert == expert]
        if not mine:
            raise KeyError(f'{tensor} is not in the recipe')
        W = np.asarray(W)
        for t in mine:
            if W.shape != (len(t.U), len(t.V)):
                raise ValueError(f'{tensor}: weight {W.shape}, recipe {(len(t.U), len(t.V))}')
        if verify:
            now = fingerprint(W)
            if any(t.base and t.base != now for t in mine):
                raise ValueError(f'{tensor}: this weight is not the original of this recipe')
        with np.errstate(over='ignore', invalid='ignore'):
            new = (W.astype('f8') + sum(t.delta() for t in mine)).astype('f4')
        if not np.isfinite(new).all():                     # finite factors can give a product that does not fit float32
            raise ValueError(f'{tensor}: the edit gives a non-finite value in float32; nothing was written')
        return new

    def random_control(self, seed=0):
        """Control: same tensors, same input side and same norm; only the output direction is random."""
        rng = np.random.default_rng(seed)
        out = []
        for t in self.terms:
            q = np.linalg.qr(t.U)[0]
            r = rng.standard_normal(t.U.shape)
            if len(q) > 2 * q.shape[1]:
                r -= q @ (q.T @ r)
            # same Gram matrix as U: the norm of U V^T stays identical
            r = np.linalg.qr(r)[0] @ np.linalg.qr(t.U)[1]
            out.append(Term(t.tensor, r, t.V, t.expert, t.base))
        return Recipe(self.name + ' (random)', self.method, out, dict(self.meta, control='random', seed=seed))

    def save(self, path):
        vectors, entries = {}, []
        for i, t in enumerate(self.terms):
            vectors[f'U{i}'], vectors[f'V{i}'] = t.U, t.V
            entries.append(dict(tensor=t.tensor, expert=t.expert, base=t.base))
        head = dict(format=FORMAT, name=self.name, method=self.method, terms=entries, meta=self.meta)
        with open(path, 'wb') as f:
            np.savez_compressed(f, header=np.array(json.dumps(head, ensure_ascii=False)), **vectors)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            head = json.loads(str(z['header']))
            if head['format'] != FORMAT:
                raise ValueError(f"unknown format: {head['format']}")
            terms = [Term(t['tensor'], z[f'U{i}'], z[f'V{i}'], t['expert'], t['base'])
                      for i, t in enumerate(head['terms'])]
        return cls(head['name'], head['method'], terms, head['meta'])

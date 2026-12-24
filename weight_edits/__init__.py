"""Weight editing methods that depend on no engine, no model and no PyTorch. numpy only.

One convention: W has shape [output, input] and y = W @ x. An activation matrix X has one token per row.
Every edit becomes a Recipe (dW = U V^T per tensor); whoever writes to the engine only has to add that.
"""
from . import conditional, directions, edits, loops, checks, engine, quantize, recipe  # noqa: F401
from .recipe import Recipe, Term  # noqa: F401

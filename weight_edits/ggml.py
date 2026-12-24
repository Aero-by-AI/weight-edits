"""Round trip through any GGML format, for quantize.kept. Needs the gguf package and a libggml-base."""
import ctypes

import numpy as np


def round_trip(kind, library):
    """kind: GGML name ('Q4_K', 'Q5_1'...). Uses GGML's own quantizer, without an importance matrix."""
    import gguf
    t = getattr(gguf.GGMLQuantizationType, kind)
    lib = ctypes.CDLL(library)
    f = lib.ggml_quantize_chunk
    f.restype = ctypes.c_size_t
    f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]

    def run(x):
        x = np.ascontiguousarray(x, 'f4')
        block, size = gguf.GGML_QUANT_SIZES[t]
        rows, n = x.reshape(-1, x.shape[-1]).shape
        dst = np.zeros((rows, n // block * size), 'u1')
        if f(int(t), x.ctypes.data, dst.ctypes.data, 0, rows, n, None) != dst.nbytes:
            raise RuntimeError('the quantizer returned an unexpected size')
        return gguf.quants.dequantize(dst, t).reshape(x.shape)
    return run

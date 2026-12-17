"""JetPack 5.1.1 TensorRT / NumPy compatibility shim."""


def ensure_numpy_bool_compat(numpy_module=None) -> bool:
    """Alias ``np.bool`` to ``np.bool_`` when removed in NumPy >= 1.24.

    JetPack 5.1.1 TensorRT 8.5 Python bindings reference ``np.bool``; restoring
    it keeps ``numpy<2`` compatible with TensorRT export and inference.
    Returns ``True`` if an alias was added, ``False`` otherwise.
    """
    if numpy_module is None:
        try:
            import numpy as numpy_module  # noqa: PLC0415
        except ImportError:
            return False

    if not hasattr(numpy_module, "bool") and hasattr(numpy_module, "bool_"):
        setattr(numpy_module, "bool", numpy_module.bool_)
        return True
    return False


ensure_numpy_bool_compat()

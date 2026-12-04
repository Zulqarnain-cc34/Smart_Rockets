"""numba is optional.

With numba installed, the physics and the GA's child-building run as compiled machine code.
Without it, plain numpy versions are used instead. Both give the same numbers
(tests/test_engines.py and tests/test_ga.py check this).
"""
try:
    import numba
    HAVE_NUMBA = True
except Exception:          # not installed, or installed but broken: numpy still works
    numba = None
    HAVE_NUMBA = False

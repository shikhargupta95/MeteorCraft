"""自动流星对齐的本地计算模块。"""

import os

# NumPy's OpenBLAS crashes or hangs when several of our threads multiply matrices at once, so it gets one thread.
# This only works before NumPy is first imported; worker processes inherit it.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

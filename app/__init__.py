import os
import sys

# On macOS (Apple Silicon), torch and faiss each ship their own OpenMP runtime, and
# loading both can segfault. One OpenMP thread avoids it. Linux doesn't need this,
# and keeping all threads there makes embedding much faster.
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

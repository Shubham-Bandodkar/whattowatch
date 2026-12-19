import os

# On macOS (Apple Silicon), torch and faiss each ship their own OpenMP runtime, and
# loading both can segfault. One thread per library avoids it and costs little here.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

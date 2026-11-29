"""Benchmark and training tools (not part of the installed package)."""
import os

# The 71 MB int8 model was removed from the package in 1.1.5. The tools here may still load its file
# to reproduce tables published before that.
os.environ.setdefault("PRONUNCIADA_LEGACY_INT8", "1")

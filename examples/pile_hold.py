import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor, GlobalCounters

def fmt(v):
    fv = float(v)
    if fv != fv:
        return "nan"
    if fv == 0.0:
        return "0.000000"
    return f"{fv:.6f}"

def show(tag, vals, times):
    x = Tensor(vals)
    GlobalCounters.reset()
    y = x
    for _ in range(times - 1):
        y = y + x
        y.realize()
    y.realize()
    k = GlobalCounters.kernel_count
    m = GlobalCounters.global_mem
    print(tag, "y", " ".join(fmt(v) for v in y.tolist()), "k", k, "m", m, "dtype", y.dtype, "n", len(vals))

if __name__ == "__main__":
    show("wide", [1.0, 2.0, 3.0, 4.0], 16)
    show("pair", [1.0, 2.0, 3.0, 4.0], 2)
    show("one", [1.0, 2.0, 3.0, 4.0], 1)

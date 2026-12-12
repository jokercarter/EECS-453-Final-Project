import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from stats import paired_bootstrap


a = np.linspace(0.0, 1.0, 50)
identical = paired_bootstrap(a, a, n_boot=1000, seed=0)
assert identical["diff"] == 0.0
assert identical["lo"] <= 0.0 <= identical["hi"]
assert identical["p"] == 1.0

rng = np.random.default_rng(123)
a = rng.random(100)
shifted = paired_bootstrap(a, a + 0.1, n_boot=1000, seed=0)
assert abs(shifted["diff"] - 0.1) < 1e-12
assert shifted["lo"] > 0.0
assert shifted["hi"] > 0.0
assert shifted["p"] < 0.01

for key in ("diff", "lo", "hi", "p"):
    assert key in shifted
    assert isinstance(shifted[key], float)

print("ALL TESTS PASSED")

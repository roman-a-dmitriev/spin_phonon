import numpy as np
from config import *
from default_parameters import *

dg_q_old = np.load(DERIVED_DIR / "dg_q_old.npy")[6:]
dg_q_new = np.load(DERIVED_DIR / "dg_q.npy")[6:]

test = dg_q_old - dg_q_new
print("test")

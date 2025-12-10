import numpy as np
from vo.geometry import skew

def test_skew():
    v = np.array([1.,2.,3.])
    S = skew(v)
    assert S.shape == (3,3)
    assert abs(S[0,1] + 3) < 1e-6

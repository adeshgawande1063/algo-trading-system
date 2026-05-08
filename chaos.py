# chaos.py
"""
Chaos indicators:
- hurst_exponent(series)
- permutation_entropy(series, order=3, delay=1)
- simple volatility z-score helper
"""

import numpy as np
import math

def hurst_exponent(ts):
    ts = np.asarray(ts).astype(np.float64)
    N = len(ts)
    if N < 20:
        return 0.5
    # rescaled range (R/S)
    sizes = np.floor(np.logspace(1, np.log10(N/2), num=10)).astype(int)
    sizes = np.unique(sizes[sizes>1])
    rs = []
    for size in sizes:
        nblocks = N // size
        vals = []
        for i in range(nblocks):
            block = ts[i*size:(i+1)*size]
            mean = np.mean(block)
            Y = np.cumsum(block - mean)
            R = np.max(Y) - np.min(Y)
            S = np.std(block, ddof=1)
            if S == 0:
                continue
            vals.append(R / S)
        if len(vals)>0:
            rs.append((size, np.mean(vals)))
    if len(rs) < 2:
        return 0.5
    sizes_log = np.log([r[0] for r in rs])
    rs_log = np.log([r[1] for r in rs])
    slope = np.polyfit(sizes_log, rs_log, 1)[0]
    hurst = slope
    if np.isnan(hurst) or np.isinf(hurst):
        return 0.5
    return float(hurst)

def permutation_entropy(time_series, order=3, delay=1):
    x = np.array(time_series)
    n = len(x)
    if n < order*delay:
        return 0.0
    permutations = {}
    for i in range(n - delay*(order-1)):
        window = x[i:(i+delay*order):delay]
        ranks = tuple(np.argsort(window))
        permutations[ranks] = permutations.get(ranks, 0) + 1
    probs = np.array(list(permutations.values()), dtype=float)
    probs /= probs.sum()
    pe = -np.sum(probs * np.log(probs + 1e-12))
    max_pe = math.log(math.factorial(order))
    return float(pe / (max_pe + 1e-12))

def vol_zscore(series, window=20):
    s = np.asarray(series)
    if len(s) < window:
        return 0.0
    vol = np.std(np.diff(np.log(s+1e-12)))
    # compute zscore against rolling window (naive)
    # user should pass series of recent vols to compare
    return float(vol)

# demo
if __name__ == "__main__":
    import numpy as np
    ts = np.cumsum(np.random.randn(500))
    print("hurst:", hurst_exponent(ts))
    print("perm:", permutation_entropy(ts, order=4))

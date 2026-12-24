# -*- coding: utf-8 -*-
"""R1-5: 局部优化 vs 多起点；边界撞击统计"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2")
from miv_model import cost_normalized, read_s2p  # noqa: E402

BASE = r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2"
S2P = r"H:\word\ADS_HFSS\myhfss\MIV\paper\paper1\s2p_v2"
OUT = r"C:\Users\13460\Documents\deepseek-harness\default-workspace\revision"
BNDS = [(1e-6, 50.0), (0.1, 1000.0), (0.1, 1e5), (0.1, 1e9), (0.1, 1e5)]
df = pd.read_csv(os.path.join(BASE, "results", "extracted_78_fixed.csv"))
main = df[df.R_nm.isin([1000, 1200, 1400])]

# 撞界统计
def hit(x, b):
    lo, hi = b
    return x <= lo * (1 + 1e-3) or x >= hi * (1 - 1e-3)

for ci, nm in enumerate(["R", "L", "Cox", "Rsi", "Csi"]):
    v = main[nm].values
    lo, hi = BNDS[ci]
    nlo = int(np.sum(v <= lo * (1 + 1e-3)))
    nhi = int(np.sum(v >= hi * (1 - 1e-3)))
    print("%-4s 下界 %2d 上界 %2d / 63  (min %.3g, max %.3g)" % (nm, nlo, nhi, v.min(), v.max()))

sel = main.groupby("R_nm").head(2).head(6)
rows = []
rng = np.random.RandomState(0)
for _, r in sel.iterrows():
    freq, sref = read_s2p(os.path.join(S2P, str(r.file)))
    f = lambda x: cost_normalized(x, freq, sref, topology="tsv_pi")
    x_ref = np.array([r.R, r.L, r.Cox, r.Rsi, r.Csi])
    j_ref = f(x_ref)

    # 单起点（对数量级中点）
    x0 = np.array([np.sqrt(b[0] * b[1]) for b in BNDS])
    r1 = minimize(f, x0, method="L-BFGS-B", bounds=BNDS, options={"maxiter": 5000, "ftol": 1e-16})

    # 20 个随机起点（对数均匀）
    best = np.inf
    far = np.inf
    succ = 0
    for k in range(20):
        xs = np.array([10 ** rng.uniform(np.log10(b[0]), np.log10(b[1])) for b in BNDS])
        rr = minimize(f, xs, method="L-BFGS-B", bounds=BNDS, options={"maxiter": 5000, "ftol": 1e-16})
        best = min(best, rr.fun)
        far = max(far, rr.fun)
        if rr.fun <= 1.01 * j_ref:
            succ += 1
    rows.append({"file": r.file, "j_ref": float(j_ref), "local": float(r1.fun),
                 "local_ratio": float(r1.fun / j_ref), "ms_best": float(best / j_ref),
                 "ms_worst": float(far / j_ref), "ms_success": succ})

D = pd.DataFrame(rows)
print("\n局部单起点: 成功率(≤1.01×DE) %d/6; ratio 中位 %.2f" % (
    int((D.local_ratio <= 1.01).sum()), D.local_ratio.median()))
print("多起点(20): 成功率 %d/6 的几何; 平均成功起点数 %.1f/20" % (
    int((D.ms_success > 0).sum()), D.ms_success.mean()))
print(D[["file", "local_ratio", "ms_best", "ms_worst", "ms_success"]].to_string(index=False))
D.to_json(os.path.join(OUT, "F_local_vs_multistart.json"), orient="records", indent=1)

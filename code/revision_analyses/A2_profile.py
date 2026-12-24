# -*- coding: utf-8 -*-
"""A2: profile likelihood + 固定 Rsi/Csi 重提取 + 约简模型 AIC/BIC"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2")
from miv_model import compute_S, cost_normalized, read_s2p  # noqa: E402

BASE = r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2"
S2P = r"H:\word\ADS_HFSS\myhfss\MIV\paper\paper1\s2p_v2"
OUT = r"C:\Users\13460\Documents\deepseek-harness\default-workspace\revision"
df = pd.read_csv(os.path.join(BASE, "results", "extracted_78_fixed.csv"))
W = np.array([[5.0, 2.0], [2.0, 5.0]])

# 边界沿用提取时的设定（R 0.01–2, L 1–50 pH, Cox 0.5–50 fF, Rsi 1e2–1e9, Csi 1–1e5 fF）
BOUNDS = [(0.01, 2.0), (1.0, 50.0), (0.5, 50.0), (1e2, 1e9), (1.0, 1e5)]
NAMES = ["R", "L", "Cox", "Rsi", "Csi"]

# ---------- 选代表几何 ----------
sel = df[(df.R_nm.isin([1000, 1200, 1400])) & (df.H_nm.isin([20000, 30000]))]
print("代表几何数:", len(sel))

prof = {}
fixed = []
for _, r in sel.iterrows():
    freq, s_ref = read_s2p(os.path.join(S2P, str(r.file)))
    x0 = np.array([r.R, r.L, r.Cox, r.Rsi, r.Csi], float)

    def cost(x):
        return cost_normalized(np.asarray(x, float), freq, s_ref, topology="tsv_pi")

    j0 = cost(x0)
    # profile over Cox
    grid = np.logspace(np.log10(max(1.0, x0[2] * 0.1)), np.log10(min(200, x0[2] * 40)), 12)
    pj = []
    for g in grid:
        def sub(x4):
            return cost([x4[0], x4[1], g, x4[2], x4[3]])
        b4 = [BOUNDS[0], BOUNDS[1], BOUNDS[3], BOUNDS[4]]
        res = minimize(sub, [x0[0], x0[1], x0[3], x0[4]], method="L-BFGS-B", bounds=b4,
                       options={"maxiter": 2000, "ftol": 1e-14})
        pj.append(res.fun)
    prof[str(r.file)] = {"Cox_grid": [float(v) for v in grid], "J": [float(v) for v in pj], "Jmin": float(j0)}

    # 固定 Rsi/Csi 在训练集中位数（这里用全部 78 的中位数）重拟 R,L,Cox
    rsi_med, csi_med = float(df.Rsi.median()), float(df.Csi.median())

    def sub3(x3):
        return cost([x3[0], x3[1], x3[2], rsi_med, csi_med])
    res = minimize(sub3, [x0[0], x0[1], x0[2]], method="L-BFGS-B", bounds=BOUNDS[:3],
                   options={"maxiter": 2000, "ftol": 1e-14})
    fixed.append({"file": r.file, "J_free": float(j0), "J_fixed": float(res.fun),
                  "x_fixed": [float(v) for v in res.x], "x_free": [float(v) for v in x0[:3]],
                  "rsi_med": rsi_med, "csi_med": csi_med})

json.dump({"profile": prof, "fixed_refit": fixed},
          open(os.path.join(OUT, "A2_profile.json"), "w", encoding="utf-8"), indent=1)
print("profile 完成:", len(prof), " 固定重拟完成:", len(fixed))
for f in fixed[:3]:
    print("  %s  Jfree=%.3e Jfixed=%.3e  dR%%=%.2f dL%%=%.2f dCox%%=%.2f" % (
        f["file"][-24:], f["J_free"], f["J_fixed"],
        100 * (f["x_fixed"][0] / f["x_free"][0] - 1),
        100 * (f["x_fixed"][1] / f["x_free"][1] - 1),
        100 * (f["x_fixed"][2] / f["x_free"][2] - 1)))

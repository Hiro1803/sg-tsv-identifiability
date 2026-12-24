# -*- coding: utf-8 -*-
"""A2b: 细化 profile likelihood（Cox, L, R），取 95% 区间"""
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
df = pd.read_csv(os.path.join(BASE, "results", "extracted_78_fixed.csv"))
BOUNDS = [(0.01, 2.0), (1.0, 50.0), (0.5, 50.0), (1e2, 1e9), (1.0, 1e5)]
NAMES = ["R", "L", "Cox", "Rsi", "Csi"]

sel = df[(df.R_nm.isin([1000, 1400])) & (df.H_nm == 30000)]
res_all = {}
for _, r in sel.iterrows():
    freq, s_ref = read_s2p(os.path.join(S2P, str(r.file)))
    x0 = np.array([r.R, r.L, r.Cox, r.Rsi, r.Csi], float)
    npt = 400 * 4 * 2
    out = {"theta": x0.tolist(), "file": str(r.file)}
    for pi in (0, 1, 2):  # R, L, Cox
        base_i = x0[pi]
        grid = base_i * np.logspace(-0.35, 0.35, 21)
        Js = []
        for g in grid:
            idx_other = [j for j in range(5) if j != pi]
            b4 = [BOUNDS[j] for j in idx_other]

            def sub(z):
                x = np.empty(5)
                x[idx_other] = z
                x[pi] = g
                return cost_normalized(x, freq, s_ref, topology="tsv_pi")
            z0 = x0[idx_other]
            m = minimize(sub, z0, method="L-BFGS-B", bounds=b4,
                         options={"maxiter": 2000, "ftol": 1e-14})
            Js.append(float(m.fun))
        Js = np.array(Js)
        Jmin = Js.min()
        # 近似 95%: RSS 增加 ≤ 3.84/npt 的相对量 —— 这里用 J ≤ Jmin*1.5 作为工程近似，并记录宽度
        inside = grid[Js <= Jmin * 1.5]
        out[NAMES[pi]] = {"grid": [float(v) for v in grid], "J": [float(v) for v in Js],
                          "Jmin": float(Jmin),
                          "lo15": float(inside.min()) if len(inside) else None,
                          "hi15": float(inside.max()) if len(inside) else None}
    res_all[str(r.file)] = out
    for pi in (0, 1, 2):
        d = out[NAMES[pi]]
        print("%s %-3s Jmin=%.2e  1.5x区间 [%.3f, %.3f] (中心 %.3f)" % (
            r.file[-22:], NAMES[pi], d["Jmin"],
            d["lo15"] or 0, d["hi15"] or 0, x0[pi]))

json.dump(res_all, open(os.path.join(OUT, "A2b_profile_fine.json"), "w", encoding="utf-8"), indent=1)
print("saved")

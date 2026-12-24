# -*- coding: utf-8 -*-
"""R2-3: 未建模的端口寄生（串联 Lp）对提取参数的影响"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2")
from miv_model import compute_S, cost_normalized, read_s2p, _mm, _series  # noqa: E402

BASE = r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2"
S2P = r"H:\word\ADS_HFSS\myhfss\MIV\paper\paper1\s2p_v2"
OUT = r"C:\Users\13460\Documents\deepseek-harness\default-workspace\revision"
BNDS = [(1e-6, 50.0), (0.1, 1000.0), (0.1, 1e5), (0.1, 1e9), (0.1, 1e5)]
df = pd.read_csv(os.path.join(BASE, "results", "extracted_78_fixed.csv"))


def s_to_abcd(S):
    s11, s12, s21, s22 = S[..., 0, 0], S[..., 0, 1], S[..., 1, 0], S[..., 1, 1]
    den = 2 * s21
    A = ((1 + s11) * (1 - s22) + s12 * s21) / den
    B = 50 * ((1 + s11) * (1 + s22) - s12 * s21) / den
    C = (1 / 50) * ((1 - s11) * (1 - s22) - s12 * s21) / den
    D = ((1 - s11) * (1 + s22) + s12 * s21) / den
    return A, B, C, D


def abcd_to_s(A, B, C, D):
    den = A + B / 50 + 50 * C + D
    out = np.empty((len(A), 2, 2), complex)
    out[..., 0, 0] = (A + B / 50 - 50 * C - D) / den
    out[..., 0, 1] = 2 * (A * D - B * C) / den
    out[..., 1, 0] = 2 / den
    out[..., 1, 1] = (-A + B / 50 - 50 * C + D) / den
    return out


sel = df[(df.R_nm.isin([1000, 1400])) & (df.H_nm.isin([20000, 40000]))]
rows = []
for _, r in sel.iterrows():
    freq, sref = read_s2p(os.path.join(S2P, str(r.file)))
    w = 2 * np.pi * freq * 1e9
    x = np.array([r.R, r.L, r.Cox, r.Rsi, r.Csi])
    for lp_ph in (5.0, 10.0, 20.0):
        S0 = compute_S("tsv_pi", x, freq)
        A, B, C, D = s_to_abcd(S0)
        zp = 1j * w * lp_ph * 1e-12
        # 两侧各串 zp
        A2 = A + C * zp
        B2 = B + D * zp
        C2 = C
        D2 = D
        A3 = A2 + B2 * zp
        B3 = B2
        C3 = C2 + D2 * zp
        D3 = D2
        Smod = abcd_to_s(A3, B3, C3, D3)
        m = minimize(lambda z: cost_normalized(z, freq, Smod, topology="tsv_pi"), x,
                     method="L-BFGS-B", bounds=BNDS, options={"maxiter": 4000, "ftol": 1e-15})
        rows.append({"file": r.file, "Lpad_pH": lp_ph, "extracted": m.x.tolist(),
                     "bias_pct": [float(100 * (m.x[i] / x[i] - 1)) for i in range(3)]})

D = pd.DataFrame(rows)
for lp in (5.0, 10.0, 20.0):
    g = D[D.Lpad_pH == lp]
    b = np.array([np.abs(x) for x in g.bias_pct])
    print("Lpad=%.0f pH: |R| 中位偏 %.1f%%  |L| %.1f%%  |Cox| %.1f%%" % (
        lp, np.median(b[:, 0]), np.median(b[:, 1]), np.median(b[:, 2])))
D.to_json(os.path.join(OUT, "G_deembed.json"), orient="records", indent=1)

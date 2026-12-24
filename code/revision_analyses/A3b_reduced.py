# -*- coding: utf-8 -*-
"""A3b: 用正文同一代价函数（含 dB 项）重拟 3/4/5 元件模型并比较 AIC/BIC 与 dB 误差"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2")
from miv_model import compute_S, cost_normalized, read_s2p, _mm, _series, _shunt, _abcd_to_s  # noqa: E402

BASE = r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2"
S2P = r"H:\word\ADS_HFSS\myhfss\MIV\paper\paper1\s2p_v2"
OUT = r"C:\Users\13460\Documents\deepseek-harness\default-workspace\revision"
W = np.array([[5.0, 2.0], [2.0, 5.0]])
df = pd.read_csv(os.path.join(BASE, "results", "extracted_78_fixed.csv"))
main = df[df.R_nm.isin([1000, 1200, 1400])].reset_index(drop=True)


def S_kind(kind, x, freq):
    w = 2 * np.pi * freq * 1e9
    if kind == "five":
        return compute_S("tsv_pi", x, freq)
    R, L = x[0], x[1]
    z = R + 1j * w * L * 1e-12
    if kind == "rl_c":
        y = 1j * w * x[2] * 1e-15
    elif kind == "rl_cox_csi":
        y = 1.0 / (1.0 / (1j * w * x[2] * 1e-15) + 1.0 / (1j * w * x[3] * 1e-15))
    elif kind == "rl_cox_rsi":
        y = 1.0 / (1.0 / (1j * w * x[2] * 1e-15) + x[3])
    else:
        raise ValueError(kind)
    return _abcd_to_s(_mm(_mm(_series(z), _shunt(y)), _mm(_shunt(y), _series(z))))


def metrics(kind, x, freq, sref):
    S = S_kind(kind, x, freq)
    rss = 0.0
    for a in range(2):
        for b in range(2):
            rss += W[a, b] * np.sum(np.abs(S[:, a, b] - sref[:, a, b]) ** 2)
    dB = 0.0
    for a in range(2):
        for b in range(2):
            r1 = 20 * np.log10(np.abs(S[:, a, b]) + 1e-30)
            r0 = 20 * np.log10(np.abs(sref[:, a, b]) + 1e-30)
            dB += np.mean((r1 - r0) ** 2)
    return float(rss), float(np.sqrt(dB / 4))


def cost_generic(kind, x, freq, sref, db_weight=0.3, db_floor=1e-4):
    S = S_kind(kind, x, freq)
    w = W[None, :, :]
    num = np.sum(w * np.abs(S - sref) ** 2)
    den = np.sum(w * np.abs(sref) ** 2) + 1e-30
    ec = num / den
    mag_r = np.abs(sref)
    mask = mag_r > db_floor
    if np.any(mask):
        db_r = 20 * np.log10(mag_r[mask])
        db_c = 20 * np.log10(np.maximum(np.abs(S)[mask], db_floor))
        wd = np.broadcast_to(W[None, :, :], mag_r.shape)[mask]
        ed = np.sum(wd * (db_c - db_r) ** 2) / (np.sum(wd * db_r ** 2) + 1e-30)
    else:
        ed = 0.0
    return float(ec + db_weight * ed)


rows = []
for _, r in main.iterrows():
    freq, sref = read_s2p(os.path.join(S2P, str(r.file)))
    n = len(freq) * 4 * 2
    x5 = np.array([r.R, r.L, r.Cox, r.Rsi, r.Csi], float)
    out = {"file": r.file}
    for kind, x0, bnds in (
        ("five", x5, [(0.01, 2), (1, 50), (0.5, 50), (1e2, 1e9), (1, 1e5)]),
        ("rl_cox_csi", np.array([r.R, r.L, r.Cox, r.Csi]), [(0.01, 2), (1, 50), (0.5, 50), (1, 1e5)]),
        ("rl_c", np.array([r.R, r.L, r.Cox]), [(0.01, 2), (1, 50), (0.5, 50)]),
    ):
        def f(x, _kind=kind, _freq=freq, _sref=sref):
            return cost_generic(_kind, x, _freq, _sref)
        res = minimize(f, x0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 4000, "ftol": 1e-15})
        rss, db = metrics(kind, res.x, freq, sref)
        k = len(res.x)
        out[kind] = {"x": [float(v) for v in res.x], "cost": float(res.fun), "rss": rss, "db": db,
                     "k": k, "aic": float(n * np.log(rss / n) + 2 * k),
                     "bic": float(n * np.log(rss / n) + k * np.log(n))}
    rows.append(out)

json.dump(rows, open(os.path.join(OUT, "A3b_reduced.json"), "w", encoding="utf-8"), indent=1)
print("几何", len(rows))
for kind in ("rl_c", "rl_cox_csi"):
    da = np.array([r[kind]["aic"] - r["five"]["aic"] for r in rows])
    dbic = np.array([r[kind]["bic"] - r["five"]["bic"] for r in rows])
    ddB = np.array([r[kind]["db"] - r["five"]["db"] for r in rows])
    print("%-12s ΔAIC中位 %+9.1f  ΔBIC中位 %+9.1f  ΔdB中位 %+.4f dB  (AIC优 %d/%d)" % (
        kind, np.median(da), np.median(dbic), np.median(ddB), int(np.sum(da < 0)), len(rows)))
print("five 的 dB 中位 %.4f" % np.median([r["five"]["db"] for r in rows]))

# -*- coding: utf-8 -*-
"""A1: 可辨识性证据包
- 加权、对数参数 Jacobian
- 奇异值谱（归一化）
- 阈值扫描 → 秩
- 逐几何秩
- 带宽实验（0.1-2 / 0.1-5 / 0.1-10 / 0.1-40 GHz）
- 参数敏感度（列范数）
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2")
from miv_model import compute_S, read_s2p  # noqa: E402

BASE = r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2"
S2P = r"H:\word\ADS_HFSS\myhfss\MIV\paper\paper1\s2p_v2"
OUT = r"C:\Users\13460\Documents\deepseek-harness\default-workspace\revision"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(os.path.join(BASE, "results", "extracted_78_fixed.csv"))
W = np.array([[5.0, 2.0], [2.0, 5.0]])
NAMES = ["R", "L", "Cox", "Rsi", "Csi"]
THRESH = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8]
BANDS = [2.0, 5.0, 10.0, 40.0]


def weighted_vec(theta, freq):
    s = compute_S("tsv_pi", theta, freq)
    out = np.empty((len(freq), 8))
    for a in range(2):
        for b in range(2):
            out[:, 2 * (a * 2 + b)] = s[:, a, b].real * np.sqrt(W[a, b])
            out[:, 2 * (a * 2 + b) + 1] = s[:, a, b].imag * np.sqrt(W[a, b])
    return out.reshape(-1)


def jac(theta, freq):
    """d vec / d log(theta)"""
    n = len(theta)
    scale = np.abs(theta) * 1e-4 + 1e-14
    base = weighted_vec(theta, freq)
    J = np.zeros((len(base), n))
    for i in range(n):
        tp, tm = theta.copy(), theta.copy()
        tp[i] += scale[i]
        tm[i] -= scale[i]
        J[:, i] = (weighted_vec(tp, freq) - weighted_vec(tm, freq)) / (2 * scale[i]) * theta[i]
    return J


rows = []
rep_sv = None
for i, r in df.iterrows():
    theta = np.array([r.R, r.L, r.Cox, r.Rsi, r.Csi], dtype=float)
    fpath = os.path.join(S2P, str(r.file))
    if not os.path.exists(fpath):
        print("missing", fpath)
        continue
    freq, s_ref = read_s2p(fpath)
    svn_all, colnorm_all, svn_bands, rank_bands = None, None, {}, {}
    for band in BANDS:
        m = freq <= band
        Jb = jac(theta, freq[m])
        sv = np.linalg.svd(Jb, compute_uv=False)
        svn = sv / sv[0]
        svn_bands[band] = [float(x) for x in svn]
        rank_bands[band] = {t: int(np.sum(svn > t)) for t in THRESH}
        if band == 40.0:
            svn_all = svn
            colnorm_all = np.linalg.norm(Jb, axis=0)
            if rep_sv is None:
                u, s, vh = np.linalg.svd(Jb)
                rep_sv = {"file": r.file, "theta": theta.tolist(),
                          "sv": [float(x) for x in s],
                          "V": [[float(x) for x in row] for row in vh],
                          "colnorm": colnorm_all.tolist()}
    rows.append({
        "file": r.file, "R_nm": r.R_nm, "H_nm": r.H_nm,
        "sv": [float(x) for x in svn_all],
        "rank_by_thresh": {t: int(np.sum(svn_all > t)) for t in THRESH},
        "band_rank": {str(b): rank_bands[b][1e-6] for b in BANDS},
        "band_rank_1e-3": {str(b): rank_bands[b][1e-3] for b in BANDS},
        "colnorm": [float(x) for x in colnorm_all],
    })

res = {"thresholds": THRESH, "bands": BANDS, "n": len(rows),
       "rows": rows, "representative": rep_sv}
json.dump(res, open(os.path.join(OUT, "A_ident.json"), "w", encoding="utf-8"), indent=1)

# summarize
sv = np.array([r["sv"] for r in rows])
print("几何数:", len(rows))
print("秩@1e-6 分布:", pd.Series([r["rank_by_thresh"][1e-6] for r in rows]).value_counts().to_dict())
for t in THRESH:
    print("  τ=%.0e  秩分布 %s" % (t, pd.Series([r["rank_by_thresh"][t] for r in rows]).value_counts().to_dict()))
print("奇异值(归一) 中位数:", np.round(np.median(sv, axis=0), 6).tolist())
print("带宽秩(1e-6) 中位数:", {b: pd.Series([r["band_rank"][str(b)] for r in rows]).median() for b in BANDS})
print("带宽秩(1e-3) 中位数:", {b: pd.Series([r["band_rank_1e-3"][str(b)] for r in rows]).median() for b in BANDS})
cn = np.array([r["colnorm"] for r in rows])
print("列范数(中位):", dict(zip(NAMES, np.round(np.median(cn, axis=0), 3).tolist())))
if rep_sv:
    print("代表几何:", rep_sv["file"], "sv:", np.round(rep_sv["sv"], 4).tolist())

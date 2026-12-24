# -*- coding: utf-8 -*-
"""E: 数据划分、分半径外部误差、GPR 复现、时间"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, DotProduct, WhiteKernel, ConstantKernel as C

sys.stdout.reconfigure(encoding="utf-8")
OUT = r"C:\Users\13460\Documents\deepseek-harness\default-workspace\revision"
BASE = r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2"
df = pd.read_csv(os.path.join(BASE, "results", "extracted_78_fixed.csv"))
TARGETS = ["R", "L", "Cox"]
main = df.R_nm.isin([1000, 1200, 1400]).values
ext = ~main


def rel_rmse(y, p):
    return float(np.sqrt(np.mean((p - y) ** 2)) / (np.mean(np.abs(y)) + 1e-30) * 100)


def gp():
    k = (C(1.0) * DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e3))
         + C(0.1) * RBF(length_scale=np.ones(2), length_scale_bounds=(1e-1, 1e2))
         + WhiteKernel(1e-8))
    return GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=8, random_state=42)


X = df[["R_nm", "H_nm"]].values.astype(float)
Y = df[TARGETS].values.astype(float)

# LORO 复现
pred = np.zeros_like(Y)
for r0 in (1000, 1200, 1400):
    tr = (df.R_nm.values != r0) & main
    te = df.R_nm.values == r0
    for t in range(3):
        m = gp(); m.fit(np.log10(X[tr]), np.log10(Y[tr, t]))
        pred[te, t] = 10 ** m.predict(np.log10(X[te]))
print("LORO 复现 relRMSE:", np.round([rel_rmse(Y[main, t], pred[main, t]) for t in range(3)], 3),
      " 平均 %.3f" % np.mean([rel_rmse(Y[main, t], pred[main, t]) for t in range(3)]))

# 外部，按半径分别
predE = np.zeros_like(Y)
for t in range(3):
    m = gp(); m.fit(np.log10(X[main]), np.log10(Y[main, t]))
    predE[ext, t] = 10 ** m.predict(np.log10(X[ext]))
for r0 in (1600.0, 2000.0):
    selr = df.R_nm.values == r0
    vals = []
    for t in range(3):
        vals.append(rel_rmse(Y[selr, t], predE[selr, t]) if selr.sum() > 1 else None)
    print("外部 R=%.1f µm (n=%d): %s" % (r0 / 1000, selr.sum(), vals))

# 拟合时间测量
t0 = time.time()
m = gp(); m.fit(np.log10(X[main]), np.log10(Y[main, 0]))
tfit = time.time() - t0
t0 = time.time()
for _ in range(1000):
    m.predict(np.log10(X[:1]))
tpred = (time.time() - t0) / 1000
print("GPR 拟合 %.3f s, 单点预测 %.2e s" % (tfit, tpred))

# HFSS 运行时间（s2p 文件 mtime 跨度 / 78）
S2P = r"H:\word\ADS_HFSS\myhfss\MIV\paper\paper1\s2p_v2"
ts = sorted(os.path.getmtime(os.path.join(S2P, f)) for f in os.listdir(S2P) if f.endswith(".s2p"))
print("s2p 文件数 %d, 时间跨度 %.1f 小时, 平均 %.1f 分钟/个" % (
    len(ts), (ts[-1] - ts[0]) / 3600, (ts[-1] - ts[0]) / 60 / max(1, len(ts) - 1)))

extract_elapsed = df.elapsed_s.values
print("提取耗时: 中位 %.1f s, 最大 %.1f s, 合计 %.1f 分钟" % (
    np.median(extract_elapsed), extract_elapsed.max(), extract_elapsed.sum() / 60))

json.dump({
    "n_by_radius": {str(k): int(v) for k, v in df.groupby("R_nm").size().items()},
    "external_by_radius": {
        "1.6": [float(rel_rmse(Y[df.R_nm.values == 1600, t], predE[df.R_nm.values == 1600, t])) for t in range(3)],
        "2.0": [float(rel_rmse(Y[df.R_nm.values == 2000, t], predE[df.R_nm.values == 2000, t])) for t in range(3)],
    },
    "gpr_fit_s": float(tfit), "gpr_predict_s": float(tpred),
    "extracted_elapsed_median_s": float(np.median(extract_elapsed)),
    "gpr_loro_rel_rmse": [float(x) for x in [rel_rmse(Y[main, t], pred[main, t]) for t in range(3)]],
}, open(os.path.join(OUT, "E_dataset.json"), "w", encoding="utf-8"), indent=1)

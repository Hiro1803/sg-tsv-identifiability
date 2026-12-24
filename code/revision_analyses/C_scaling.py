# -*- coding: utf-8 -*-
"""C: 标度律修订
1) Bessel 精确趋肤解 vs DC 与原文近似
2) 解析式的对数指数（L、Cox）
3) R = aH/r^2 + b 拟合对比幂律
4) 幂律的 95% CI 与外样本
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import jv

sys.stdout.reconfigure(encoding="utf-8")
BASE = r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2"
OUT = r"C:\Users\13460\Documents\deepseek-harness\default-workspace\revision"
df = pd.read_csv(os.path.join(BASE, "results", "extracted_78_fixed.csv"))
main = df.R_nm.isin([1000, 1200, 1400])
d = df[main].copy()

rho = 1.68e-8
mu0 = 4 * np.pi * 1e-7
eps0 = 8.854e-12
eox = 3.9
tox = 0.2e-6
f40 = 40e9
w = 2 * np.pi * f40
delta = np.sqrt(2 * rho / (w * mu0))
print("delta(40GHz) = %.4f um" % (delta * 1e6))

r = d.R_nm.values * 1e-9
H = d.H_nm.values * 1e-9
R_dc = rho * H / (np.pi * r ** 2)
R_ex_paper = R_dc * (1 + (r / delta) ** 2 / 48)          # 原文写法
R_ex_wrong4 = R_dc * (1 + (r / delta) ** 4 / 48)         # 常见小量展开
k = (1 - 1j) / delta
kr = k * r
Z_int = (rho * k / (2 * np.pi * r)) * (jv(0, kr) / jv(1, kr))  # 单位长度内阻抗
R_ac = Z_int.real * H
L_int = Z_int.imag / w * H

Rext = 2 * d.R.values
Lext = 2 * d.L.values * 1e-12
Cext = 2 * d.Cox.values * 1e-15

L_form = (mu0 * H / (2 * np.pi)) * (np.log(2 * H / r) - 0.75)
C_form = 2 * np.pi * eps0 * eox * H / np.log(1 + tox / r)

res = {}

res["R"] = {
    "extracted": [float(Rext.min()), float(Rext.max())],
    "dc": [float(R_dc.min()), float(R_dc.max())],
    "ac_exact_40GHz": [float(R_ac.min()), float(R_ac.max())],
    "paper_formula": [float(R_ex_paper.min()), float(R_ex_paper.max())],
    "r_over_delta": [float((r / delta).min()), float((r / delta).max())],
    "median_dev_exact": float(np.median((R_ac - Rext) / Rext) * 100),
    "max_dev_exact": float(np.max(np.abs((R_ac - Rext) / Rext)) * 100),
    "median_dev_dc": float(np.median((R_dc - Rext) / Rext) * 100),
}


def loglog(xH, xr, y):
    A = np.column_stack([np.ones(len(y)), np.log(xr), np.log(xH)])
    coef, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
    pred = np.exp(A @ coef)
    return coef, pred


def rel_rmse(y, p):
    return float(np.sqrt(np.mean((p - y) ** 2)) / np.mean(y) * 100)


# 解析公式自身的指数（在同一 63 点上回归）
cL, predL = loglog(H, r, L_form)
cC, predC = loglog(H, r, C_form)
cL_ext, predL_ext = loglog(H, r, Lext)
cC_ext, predC_ext = loglog(H, r, Cext)
cR_ext, predR_ext = loglog(H, r, Rext)
res["exp"] = {
    "L_formula": {"p_radius": float(cL[1]), "q_height": float(cL[2])},
    "L_extracted": {"p_radius": float(cL_ext[1]), "q_height": float(cL_ext[2])},
    "Cox_formula": {"p_radius": float(cC[1]), "q_height": float(cC[2])},
    "Cox_extracted": {"p_radius": float(cC_ext[1]), "q_height": float(cC_ext[2])},
    "R_extracted": {"p_radius": float(cR_ext[1]), "q_height": float(cR_ext[2])},
}

# R = a H / r^2 + b
def f_rb(X, a, b):
    Hh, rr = X
    return a * Hh / rr ** 2 + b


popt, pcov = curve_fit(f_rb, (H, r), Rext, p0=[1e-6, 0])
pred_rb = f_rb((H, r), *popt)
res["R_models"] = {
    "powerlaw": {"rel_rmse": rel_rmse(Rext, predR_ext), "params": [float(x) for x in cR_ext],
                 "r2": float(1 - np.sum((Rext - predR_ext) ** 2) / np.sum((Rext - Rext.mean()) ** 2))},
    "aH_over_r2_plus_b": {"rel_rmse": rel_rmse(Rext, pred_rb), "a": float(popt[0]), "b": float(popt[1]),
                          "r2": float(1 - np.sum((Rext - pred_rb) ** 2) / np.sum((Rext - Rext.mean()) ** 2))},
}

# 幂律 95% CI（用协方差）
def ci_loglog(xH, xr, y):
    A = np.column_stack([np.ones(len(y)), np.log(xr), np.log(xH)])
    coef, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
    resid = np.log(y) - A @ coef
    s2 = resid @ resid / (len(y) - 3)
    cov = s2 * np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(cov))
    return coef, se


for nm, y, form in (("R", Rext, L_form), ("L", Lext, None), ("Cox", Cext, None)):
    c, se = ci_loglog(H, r, y)
    res.setdefault("ci", {})[nm] = {"p": float(c[1]), "p_se": float(se[1]),
                                    "q": float(c[2]), "q_se": float(se[2])}

# 外样本：用主网格拟合，预测 R=1.6/2.0 µm 的 15 点
ext = df[~main].copy()
r_e = ext.R_nm.values * 1e-9
H_e = ext.H_nm.values * 1e-9
for nm, ycol, factor in (("R", "R", 2), ("L", "L", 2), ("Cox", "Cox", 2)):
    c, _ = loglog(H, r, d[ycol].values * factor)
    yhat = np.exp(c[0] + c[1] * np.log(r_e) + c[2] * np.log(H_e))
    ytrue = ext[ycol].values * factor
    res.setdefault("external", {})[nm] = {
        "rel_rmse": rel_rmse(ytrue, yhat),
        "median_abs_dev_pct": float(np.median(np.abs(yhat - ytrue) / ytrue) * 100),
    }

json.dump(res, open(os.path.join(OUT, "C_scaling.json"), "w", encoding="utf-8"), indent=1)

print("\nR 区间: 提取 %.3f–%.3f | DC %.3f–%.3f | 精确AC40G %.3f–%.3f | 原文公式 %.3f–%.3f" % (
    *res["R"]["extracted"], *res["R"]["dc"], *res["R"]["ac_exact_40GHz"], *res["R"]["paper_formula"]))
print("  r/δ 范围 %.2f–%.2f" % tuple(res["R"]["r_over_delta"]))
print("  精确 AC 相对提取 中位偏差 %.1f%%, 最大 %.1f%%；DC 中位 %.1f%%" % (
    res["R"]["median_dev_exact"], res["R"]["max_dev_exact"], res["R"]["median_dev_dc"]))
print("\n指数:")
for k, v in res["exp"].items():
    print("  %-12s p=%.3f  q=%.3f" % (k, v["p_radius"], v["q_height"]))
print("\nR 模型: 幂律 relRMSE %.2f%% R²=%.4f | aH/r²+b relRMSE %.2f%% R²=%.4f (a=%.3e, b=%.3f)" % (
    res["R_models"]["powerlaw"]["rel_rmse"], res["R_models"]["powerlaw"]["r2"],
    res["R_models"]["aH_over_r2_plus_b"]["rel_rmse"], res["R_models"]["aH_over_r2_plus_b"]["r2"],
    res["R_models"]["aH_over_r2_plus_b"]["a"], res["R_models"]["aH_over_r2_plus_b"]["b"]))
print("\nCI:")
for k, v in res["ci"].items():
    print("  %-4s p=%.3f±%.3f  q=%.3f±%.3f" % (k, v["p"], v["p_se"], v["q"], v["q_se"]))
print("\n外样本 relRMSE:")
for k, v in res["external"].items():
    print("  %-4s %.2f%%  (中位|相对偏差| %.2f%%)" % (k, v["rel_rmse"], v["median_abs_dev_pct"]))

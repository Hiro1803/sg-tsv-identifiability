# -*- coding: utf-8 -*-
"""D: 闭环误差分解
e_ext  : 提取误差（用逐几何提取值重算 S vs HFSS）
e_prop : 参数预测误差传播（预测参数 vs 提取参数）
e_pred : 总闭环误差（预测参数重算 vs HFSS） = e_ext ⊕ e_prop
对照   : 闭式解 / 中位数参数 / 标度律 / 三元件约简模型
并检查 |S21| 的系统性趋势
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
df = pd.read_csv(os.path.join(BASE, "results", "extracted_78_fixed.csv"))
cl = json.load(open(os.path.join(BASE, "results", "ml", "closure_results.json"), encoding="utf-8"))
pp = pd.DataFrame(cl["per_point"])
main = df[df.R_nm.isin([1000, 1200, 1400])].reset_index(drop=True)
rho, mu0, eps0 = 1.68e-8, 4e-7 * np.pi, 8.854e-12
eox, tox = 3.9, 0.2e-6

red = json.load(open(os.path.join(OUT, "A3b_reduced.json"), encoding="utf-8"))
red_by_file = {r["file"]: r for r in red}
med = main[["R", "L", "Cox", "Rsi", "Csi"]].median().values

rows = []
for _, r in main.iterrows():
    f, sref = read_s2p(os.path.join(S2P, str(r.file)))
    th_ext = np.array([r.R, r.L, r.Cox, r.Rsi, r.Csi], float)
    pr = pp[pp.file == r.file]
    if len(pr) == 0:
        continue
    th_pred = np.array([pr.iloc[0].R, pr.iloc[0].L, pr.iloc[0].Cox, pr.iloc[0].Rsi, pr.iloc[0].Csi], float)

    def s11db(S):
        return 20 * np.log10(np.abs(S[:, 0, 0]) + 1e-30)

    def s21db(S):
        return 20 * np.log10(np.abs(S[:, 1, 0]) + 1e-30)

    Se = compute_S("tsv_pi", th_ext, f)
    Sp = compute_S("tsv_pi", th_pred, f)
    e_ext = float(np.sqrt(np.mean((s11db(Se) - s11db(sref)) ** 2)))
    e_ap = float(np.sqrt(np.mean((s21db(Se) - s21db(sref)) ** 2)))
    e_pred = float(np.sqrt(np.mean((s11db(Sp) - s11db(sref)) ** 2)))
    e_prop = float(np.sqrt(np.mean((s11db(Sp) - s11db(Se)) ** 2)))
    e21 = float(np.sqrt(np.mean((s21db(Sp) - s21db(sref)) ** 2)))

    r0, H0 = r.R_nm * 1e-9, r.H_nm * 1e-9
    # 闭式解（每臂/单元值）：总电阻 DC/2、总电感式/2、Cox 同轴式/2
    th_closed = np.array([rho * H0 / (np.pi * r0 ** 2) / 2,
                          (mu0 * H0 / (2 * np.pi)) * (np.log(2 * H0 / r0) - 0.75) / 2 * 1e12,
                          2 * np.pi * eps0 * eox * H0 / np.log(1 + tox / r0) / 2 * 1e15,
                          med[3], med[4]])
    Sc = compute_S("tsv_pi", th_closed, f)
    e_closed = float(np.sqrt(np.mean((s11db(Sc) - s11db(sref)) ** 2)))

    Sm = compute_S("tsv_pi", med, f)
    e_med = float(np.sqrt(np.mean((s11db(Sm) - s11db(sref)) ** 2)))

    rr = red_by_file.get(str(r.file))
    e_red = None
    if rr and "rl_c" in rr:
        x = rr["rl_c"]["x"]
        S3 = compute_S("reduced3", x, f) if False else None
        # 用与 A3 相同的 3 元件模型
        from miv_model import _mm, _series, _shunt, _abcd_to_s
        w = 2 * np.pi * f * 1e9
        z = x[0] + 1j * w * x[1] * 1e-12
        y = 1j * w * x[2] * 1e-15
        S3 = _abcd_to_s(_mm(_mm(_series(z), _shunt(y)), _mm(_shunt(y), _series(z))))
        e_red = float(np.sqrt(np.mean((s11db(S3) - s11db(sref)) ** 2)))

    rows.append({"file": r.file, "R_nm": r.R_nm, "H_nm": r.H_nm,
                 "e_ext": e_ext, "e_prop": e_prop, "e_pred": e_pred,
                 "e21": e21, "e_closed": e_closed, "e_med": e_med, "e_red": e_red})

D = pd.DataFrame(rows)
json.dump(rows, open(os.path.join(OUT, "D_closure.json"), "w", encoding="utf-8"), indent=1)

print("几何数", len(D))
for col in ("e_ext", "e_prop", "e_pred", "e_closed", "e_med", "e_red"):
    v = D[col].dropna()
    print("  %-8s 中位 %.4f  均值 %.4f  最大 %.4f dB" % (col, v.median(), v.mean(), v.max()))
print("\n逐折（按 R_nm）:")
for R0, g in D.groupby("R_nm"):
    print("  R=%.1f µm  n=%2d  提取中位 %.4f  总闭环中位 %.4f  最大 %.4f" % (
        R0 / 1000, len(g), g.e_ext.median(), g.e_pred.median(), g.e_pred.max()))
print("\n|S21| 偏差: 中位 %.4f 最大 %.4f dB" % (D.e21.median(), D.e21.max()))

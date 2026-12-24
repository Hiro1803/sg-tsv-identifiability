# -*- coding: utf-8 -*-
"""C2: 频带平均的精确交流电阻；逐点夹逼检查；Cox 上界敏感性"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import jv

sys.stdout.reconfigure(encoding="utf-8")
BASE = r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2"
OUT = r"C:\Users\13460\Documents\deepseek-harness\default-workspace\revision"
df = pd.read_csv(os.path.join(BASE, "results", "extracted_78_fixed.csv"))
d = df[df.R_nm.isin([1000, 1200, 1400])].copy()
rho, mu0 = 1.68e-8, 4e-7 * np.pi
r = d.R_nm.values * 1e-9
H = d.H_nm.values * 1e-9
Rext = 2 * d.R.values

freq = np.linspace(0.1, 40, 400) * 1e9
Rac_f = []
for f in freq:
    w = 2 * np.pi * f
    delta = np.sqrt(2 * rho / (w * mu0))
    k = (1 - 1j) / delta
    Z = (rho * k / (2 * np.pi * r)) * (jv(0, k * r) / jv(1, k * r))
    Rac_f.append(Z.real * H)
Rac_f = np.array(Rac_f)          # [nfreq, ngeom]
R_avg = Rac_f.mean(axis=0)

R_dc = rho * H / (np.pi * r ** 2)
bracket = (Rext > R_dc) & (Rext < R_avg)
print("R_avg(0.1-40GHz) 范围 %.3f–%.3f Ω" % (R_avg.min(), R_avg.max()))
print("提取值介于 DC 与频带平均AC之间的几何: %d/%d" % (bracket.sum(), len(bracket)))
print("频带平均 AC 相对提取 中位偏差 %+.1f%%  最大 %.1f%%" % (
    np.median((R_avg - Rext) / Rext) * 100, np.max(np.abs((R_avg - Rext) / Rext)) * 100))
print("40GHz 精确相对提取 中位偏差 %+.1f%%" % (np.median((Rac_f[-1] - Rext) / Rext) * 100))
print("R 最大偏差的 (R,H):", d.R_nm.values[np.argmax(np.abs((R_avg - Rext) / Rext))],
      d.H_nm.values[np.argmax(np.abs((R_avg - Rext) / Rext))])

json.dump({"R_avg": [float(R_avg.min()), float(R_avg.max())],
           "bracket_frac": float(bracket.mean()),
           "median_dev_avg": float(np.median((R_avg - Rext) / Rext) * 100),
           "max_dev_avg": float(np.max(np.abs((R_avg - Rext) / Rext)) * 100)},
          open(os.path.join(OUT, "C2_skin.json"), "w", encoding="utf-8"), indent=1)

# -*- coding: utf-8 -*-
import json
import sys

import numpy as np

sys.path.insert(0, r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2")
from miv_model import read_s2p  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
D = r"H:\word\ADS_HFSS\myhfss\MIV\paper\paper1\meshconv"
M = r"H:\word\ADS_HFSS\myhfss\MIV\paper\paper1\s2p_v2\SG-MIVv2_R1000_H20000.s2p"

files = {
    "coarse": D + r"\mesh_coarse_R1000_H20000.s2p",
    "medium": D + r"\mesh_medium_R1000_H20000.s2p",
    "fine": D + r"\mesh_fine_R1000_H20000.s2p",
    "orig_medium": M,
}

S = {}
for k, p in files.items():
    f, s = read_s2p(p)
    S[k] = (f, s)
    print(k, len(f), f[0], f[-1], "S11@40GHz=%.3f dB" % (20 * np.log10(abs(s[-1, 0, 0]))))

# 判断 orig_medium 与 mesh_medium 是否一致
f1, s1 = S["medium"]; f2, s2 = S["orig_medium"]
print("\nmedium(vs orig) max |ΔS| :", float(np.max(np.abs(s1 - s2))))


def db(s):
    return 20 * np.log10(np.maximum(np.abs(s), 1e-30))


out = {}
for a, b in (("coarse", "medium"), ("medium", "fine"), ("coarse", "fine")):
    fa, sa = S[a]; fb, sb = S[b]
    d11 = db(sa[:, 0, 0]) - db(sb[:, 0, 0])
    d21 = db(sa[:, 1, 0]) - db(sb[:, 1, 0])
    r = {
        "S11_rms_dB": float(np.sqrt(np.mean(d11 ** 2))),
        "S11_max_dB": float(np.max(np.abs(d11))),
        "S21_rms_dB": float(np.sqrt(np.mean(d21 ** 2))),
        "S21_max_dB": float(np.max(np.abs(d21))),
        "S11_rms_lin": float(np.sqrt(np.mean(np.abs(sa[:, 0, 0] - sb[:, 0, 0]) ** 2))),
    }
    out["%s-%s" % (a, b)] = r
    print("%-14s S11 rms %.4f dB  max %.4f dB | S21 rms %.5f dB max %.5f dB | lin S11 rms %.2e" % (
        a + "-" + b, r["S11_rms_dB"], r["S11_max_dB"], r["S21_rms_dB"], r["S21_max_dB"], r["S11_rms_lin"]))

json.dump(out, open(r"C:\Users\13460\Documents\deepseek-harness\default-workspace\revision\mesh_conv_results.json", "w"),
          indent=1)
print("\nsaved mesh_conv_results.json")

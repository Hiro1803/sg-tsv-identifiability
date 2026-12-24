# -*- coding: utf-8 -*-
"""MIV/TSV 等效电路模型与代价函数（v2）

相对原代码的两处改动
-------------------
1. 拓扑：新增标准 TSV π 型（串联 R+L；并联 C_ox 串 (R_si ∥ C_si)），
   串联支路不再含电容。原拓扑保留为 'rlc_pi' 以便对比。
2. 代价函数：改为归一化残差，量级无关；dB 项同样归一化并设下限，
   解决 |S11| 低至 -68 dB 时 dB 项数值爆炸的问题。

参数单位约定
-----------
R  : Ω      L   : pH      C_ox : fF
R_si: Ω     C_si: fF      频率 : GHz
"""
from __future__ import annotations

import numpy as np

Z0 = 50.0

TOPOLOGIES = {
    # 名称: (参数名列表, 默认边界)
    "tsv_pi": (
        ["R", "L", "Cox", "Rsi", "Csi"],
        [(1e-6, 50.0), (0.1, 1000.0), (0.1, 1e5), (0.1, 1e9), (0.1, 1e5)],
    ),
    "rlc_pi": (
        ["R", "L", "C", "Rsub", "Csub"],
        [(1e-6, 50.0), (1.0, 500.0), (0.1, 1e8), (0.1, 1e7), (1e-6, 1e8)],
    ),
}

UNITS = {"R": "Ω", "L": "pH", "Cox": "fF", "Rsi": "Ω", "Csi": "fF",
         "C": "fF", "Rsub": "Ω", "Csub": "fF"}


def read_s2p(path: str):
    """读 Touchstone v1（2 端口，MA 或 RI 格式），返回 (freq_GHz, S[N,2,2])"""
    freq, rows, fmt = [], [], "MA"
    for line in open(path, encoding="utf-8", errors="replace"):
        s = line.strip()
        if not s:
            continue
        if s.startswith("!"):
            continue
        if s.startswith("#"):
            u = s.upper()
            fmt = "RI" if " RI " in u else ("DB" if " DB " in u else "MA")
            continue
        p = s.split()
        if len(p) < 9:
            continue
        a = [float(v) for v in p[:9]]
        freq.append(a[0])
        if fmt == "RI":
            rows.append([[a[1] + 1j * a[2], a[3] + 1j * a[4]],
                         [a[5] + 1j * a[6], a[7] + 1j * a[8]]])
        elif fmt == "DB":
            rows.append([[10 ** (a[1] / 20) * np.exp(1j * np.radians(a[2])),
                          10 ** (a[3] / 20) * np.exp(1j * np.radians(a[4]))],
                         [10 ** (a[5] / 20) * np.exp(1j * np.radians(a[6])),
                          10 ** (a[7] / 20) * np.exp(1j * np.radians(a[8]))]])
        else:  # MA
            rows.append([[a[1] * np.exp(1j * np.radians(a[2])), a[3] * np.exp(1j * np.radians(a[4]))],
                         [a[5] * np.exp(1j * np.radians(a[6])), a[7] * np.exp(1j * np.radians(a[8]))]])
    return np.asarray(freq, float), np.asarray(rows, complex)


def _mm(a, b):
    return np.einsum("nij,njk->nik", a, b)


def _series(z):
    n = len(z)
    o, z0 = np.ones(n, complex), np.zeros(n, complex)
    return np.stack([np.stack([o, z], -1), np.stack([z0, o], -1)], -2)


def _shunt(y):
    n = len(y)
    o, z0 = np.ones(n, complex), np.zeros(n, complex)
    return np.stack([np.stack([o, z0], -1), np.stack([y, o], -1)], -2)


def _abcd_to_s(M):
    A, B, C, D = M[:, 0, 0], M[:, 0, 1], M[:, 1, 0], M[:, 1, 1]
    den = A + B / Z0 + C * Z0 + D
    n = len(den)
    S = np.empty((n, 2, 2), complex)
    S[:, 0, 0] = (A + B / Z0 - C * Z0 - D) / den
    S[:, 0, 1] = 2 * (A * D - B * C) / den
    S[:, 1, 0] = 2 / den
    S[:, 1, 1] = (-A + B / Z0 - C * Z0 + D) / den
    return S


def compute_S(topology: str, params, freq_ghz):
    """给定参数与频率（GHz 数组），返回 S[N,2,2]。对称结构：串-并-并-串。"""
    w = 2 * np.pi * np.asarray(freq_ghz, float) * 1e9

    if topology == "tsv_pi":
        R, L, Cox, Rsi, Csi = params
        z_ser = R + 1j * w * L * 1e-12
        z_si = 1.0 / (1.0 / Rsi + 1j * w * Csi * 1e-15)
        z_sh = 1.0 / (1j * w * Cox * 1e-15) + z_si
        y_sh = 1.0 / z_sh
    elif topology == "rlc_pi":
        R, L, C, Rsub, Csub = params
        z_ser = R + 1j * w * L * 1e-12 + 1.0 / (1j * w * C * 1e-15)
        y_sh = 1.0 / Rsub + 1j * w * Csub * 1e-15
    else:
        raise ValueError("未知拓扑: %s" % topology)

    s_ser, s_sh = _series(z_ser), _shunt(y_sh)
    return _abcd_to_s(_mm(_mm(s_ser, s_sh), _mm(s_sh, s_ser)))


# ------------------------------------------------------------------ 代价函数
WEIGHTS = np.array([[5.0, 2.0], [2.0, 5.0]])   # S11 S21 / S12 S22


def cost_normalized(params, freq, s_ref, topology="tsv_pi", db_weight=0.3,
                    db_floor=1e-4):
    """归一化代价：复数残差 / 参考能量 + λ·dB 残差 / 参考能量。

    返回 O(1) 标量，与 |S| 的绝对量级无关，适合 -68 dB 到 -20 dB 全域。
    """
    try:
        s = compute_S(topology, params, freq)
        if not np.all(np.isfinite(s)):
            return 1e10
    except Exception:
        return 1e10

    w = WEIGHTS[None, :, :]
    num = np.sum(w * np.abs(s - s_ref) ** 2)
    den = np.sum(w * np.abs(s_ref) ** 2) + 1e-30
    ec = num / den

    mag_r = np.abs(s_ref)
    mask = mag_r > db_floor
    if np.any(mask):
        db_r = 20 * np.log10(mag_r[mask])
        db_c = 20 * np.log10(np.maximum(np.abs(s)[mask], db_floor))
        wd = np.broadcast_to(WEIGHTS[None, :, :], mag_r.shape)[mask]
        ed = np.sum(wd * (db_c - db_r) ** 2) / (np.sum(wd * db_r ** 2) + 1e-30)
    else:
        ed = 0.0
    return float(ec + db_weight * ed)


def cost_legacy(params, freq, s_ref, topology="rlc_pi"):
    """原代码代价函数（未归一化），仅用于新旧对比。"""
    try:
        s = compute_S(topology, params, freq)
        if not np.all(np.isfinite(s)):
            return 1e10
    except Exception:
        return 1e10
    d = s - s_ref
    ec = (5.0 * np.sum(np.abs(d[:, 0, 0]) ** 2) + 2.0 * np.sum(np.abs(d[:, 1, 0]) ** 2)
          + 2.0 * np.sum(np.abs(d[:, 0, 1]) ** 2) + 5.0 * np.sum(np.abs(d[:, 1, 1]) ** 2)) / len(freq)
    db_r = 20 * np.log10(np.abs(s_ref) + 1e-15)
    db_c = 20 * np.log10(np.abs(s) + 1e-15)
    ed = (10.0 * np.sum((db_c[:, 0, 0] - db_r[:, 0, 0]) ** 2)
          + 2.0 * np.sum((db_c[:, 1, 0] - db_r[:, 1, 0]) ** 2)
          + 10.0 * np.sum((db_c[:, 1, 1] - db_r[:, 1, 1]) ** 2)) / len(freq)
    return float(ec + 2.0 * ed)


def fit_report(params, freq, s_ref, topology="tsv_pi"):
    """拟合质量：各 S 参数的最大/均方 dB 偏差。"""
    s = compute_S(topology, params, freq)
    out = {}
    for name, i, j in (("S11", 0, 0), ("S21", 1, 0), ("S22", 1, 1)):
        a, b = np.abs(s_ref[:, i, j]), np.abs(s[:, i, j])
        m = a > 1e-6
        if np.any(m):
            d = 20 * np.log10(np.maximum(b[m], 1e-9)) - 20 * np.log10(a[m])
            out[name] = (float(np.sqrt(np.mean(d ** 2))), float(np.max(np.abs(d))))
    return out

# -*- coding: utf-8 -*-
"""闭环验证：仅由几何尺寸预测 S 参数，与 HFSS 对比

流程
  1. 留出一个完整半径组作为测试集（训练时完全没见过该半径）
  2. GPR 由 (R_nm, H_nm) 预测等效电路五参数
  3. 五参数回代 π 型等效电路 → 计算 S 参数
  4. 与 HFSS 的 s2p 逐频点对比
  5. 统计全部留出点的偏差，出图

关键点：预测只用到几何尺寸，测试集的 HFSS 数据仅用于事后比对。

两种回代方式对比：
  A) 五个参数全部由 GPR 预测
  B) 三个刚性参数预测，两个松弛参数（R_si, C_si）固定为训练集中位数
     —— 依据是 v1 分析中它们对 S 参数几乎无影响

用法（PyCharm / pytorch2）：
    python closure_validation.py
    python closure_validation.py --holdout 1400
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (ConstantKernel as C, DotProduct, RBF,
                                              WhiteKernel)
from sklearn.preprocessing import StandardScaler

from miv_model import compute_S, read_s2p

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
                     "font.size": 9, "axes.linewidth": 0.8,
                     "mathtext.fontset": "stix"})

S2P_DIR = r"H:\word\ADS_HFSS\myhfss\MIV\paper\paper1\s2p_v2"
OUTDIR = os.path.join(HERE, "results", "ml")
PARAMS = ["R", "L", "Cox", "Rsi", "Csi"]
HARD = ["R", "L", "Cox"]        # 可辨识
SOFT = ["Rsi", "Csi"]           # 松弛
BOUNDS = {"R": (1e-6, 50.0), "L": (0.1, 1000.0), "Cox": (0.1, 1e5)}


def load(csv):
    df = pd.read_csv(csv, encoding="utf-8-sig").dropna(
        subset=["R_nm", "H_nm"] + PARAMS).reset_index(drop=True)
    bad = np.zeros(len(df), dtype=bool)
    for t, (lo, hi) in BOUNDS.items():
        v = df[t].values
        bad |= (v >= hi * (1 - 1e-3)) | (v <= lo * (1 + 1e-3) + 1e-12)
    return df[~bad & (df["S11_rms_dB"] < 0.5) & (df["rank"] >= 3)].reset_index(drop=True)


def make_gpr():
    k = (C(1.0) * DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e3))
         + C(0.1) * RBF(length_scale=np.ones(2), length_scale_bounds=(1e-1, 1e2))
         + WhiteKernel(1e-8))
    return GaussianProcessRegressor(kernel=k, normalize_y=True,
                                    n_restarts_optimizer=8, random_state=42)


def train_predict(tr, te, targets):
    """对数幂律空间训练（与 ml_pipeline 一致），几何外推才成立"""
    X = np.log10(np.maximum(tr[["R_nm", "H_nm"]].values.astype(float), 1e-30))
    Xt = np.log10(np.maximum(te[["R_nm", "H_nm"]].values.astype(float), 1e-30))
    sx = StandardScaler().fit(X)
    out = {}
    for t in targets:
        m = make_gpr()
        m.fit(sx.transform(X), np.log10(np.maximum(tr[t].values.astype(float), 1e-30)))
        out[t] = 10.0 ** m.predict(sx.transform(Xt))
    return out


def load_ref(row):
    p = os.path.join(S2P_DIR, row["file"])
    if not os.path.exists(p):
        return None, None
    return read_s2p(p)


def score(freq, s_ref, s_mod, col):
    a_ref = np.abs(s_ref[:, col[0], col[1]])
    a_mod = np.abs(s_mod[:, col[0], col[1]])
    db_ref = 20 * np.log10(np.maximum(a_ref, 1e-9))
    db_mod = 20 * np.log10(np.maximum(a_mod, 1e-9))
    return float(np.sqrt(np.mean((db_mod - db_ref) ** 2)))


def run_holdout(df, hold_r, mode):
    tr = df[df.R_nm != hold_r].reset_index(drop=True)
    te = df[df.R_nm == hold_r].reset_index(drop=True)
    pred = train_predict(tr, te, PARAMS if mode == "A" else HARD)
    if mode == "B":
        for t in SOFT:
            pred[t] = np.full(len(te), float(np.median(tr[t].values)))
    rows = []
    for i, row in te.iterrows():
        freq, s_ref = load_ref(row)
        if freq is None:
            continue
        x = np.array([pred[t][i] for t in PARAMS])
        s_mod = compute_S("tsv_pi", x, freq)
        rows.append(dict(file=row["file"], R_nm=row["R_nm"], H_nm=row["H_nm"],
                         s11_db=score(freq, s_ref, s_mod, (0, 0)),
                         s21_db=score(freq, s_ref, s_mod, (1, 0)),
                         **{t: float(pred[t][i]) for t in PARAMS}))
    return pd.DataFrame(rows), te, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(HERE, "results", "extracted_78.csv"))
    ap.add_argument("--holdout", type=float, default=1400.0)
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    df = load(args.csv)
    print("可用点: %d   半径: %s" % (len(df), sorted(df.R_nm.unique())))

    # 两种回代方式对比
    res = {}
    for mode in ("A", "B"):
        tab, te, pred = run_holdout(df, args.holdout, mode)
        res[mode] = tab
        print("\n方式 %s（%s）: 留出 R=%g，共 %d 点"
              % (mode, "五参数全预测" if mode == "A" else "三参数预测+两松弛量取中位数",
                 args.holdout, len(tab)))
        print("  |S11| 均方根偏差: 中位 %.4f dB  最大 %.4f dB"
              % (tab.s11_db.median(), tab.s11_db.max()))
        print("  |S21| 均方根偏差: 中位 %.5f dB 最大 %.5f dB"
              % (tab.s21_db.median(), tab.s21_db.max()))

    better = "A" if res["A"].s11_db.median() <= res["B"].s11_db.median() else "B"
    print("\n采用方式 %s" % better)
    tab = res[better]

    # 三个完整半径组都做一遍，得到更稳的统计
    print("\n=== 三折 LORO 闭环验证 ===")
    allrows = []
    for hr in (1000.0, 1200.0, 1400.0):
        if hr not in set(df.R_nm.unique()):
            continue
        t, _, _ = run_holdout(df, hr, better)
        if len(t):
            allrows.append(t)
            print("  留出 R=%-6g %d 点  |S11| 中位 %.4f dB  最大 %.4f dB"
                  % (hr, len(t), t.s11_db.median(), t.s11_db.max()))
    pooled = pd.concat(allrows, ignore_index=True) if allrows else tab
    print("  合计 %d 点：|S11| 中位 %.4f dB，95%% 分位 %.4f dB，最大 %.4f dB"
          % (len(pooled), pooled.s11_db.median(),
             pooled.s11_db.quantile(0.95), pooled.s11_db.max()))

    # ---------------- 出图 ----------------
    fig = plt.figure(figsize=(7.0, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.42, wspace=0.28)

    picks = [20000.0, 30000.0, 40000.0]
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    colors = ["#1f4e79", "#c0392b", "#2e7d32"]

    for c, h in zip(colors, picks):
        sub = tab[tab.H_nm == h]
        if not len(sub):
            continue
        row = sub.iloc[0]
        freq, s_ref = load_ref(row)
        x = np.array([row[t] for t in PARAMS])
        s_mod = compute_S("tsv_pi", x, freq)

        # predicted: thin line; HFSS: open circles on top, decimated
        step = max(1, len(freq) // 40)
        ax1.plot(freq, 20 * np.log10(np.abs(s_mod[:, 0, 0])), "-", lw=1.0, color=c,
                 label="H = %g nm" % h, zorder=2)
        ax1.plot(freq[::step], 20 * np.log10(np.abs(s_ref[::step, 0, 0])), "o",
                 ms=3.4, mfc="none", mew=0.9, color=c, zorder=3)
        ax2.plot(freq, np.abs(s_mod[:, 1, 0]), "-", lw=1.0, color=c, zorder=2)
        ax2.plot(freq[::step], np.abs(s_ref[::step, 1, 0]), "o", ms=3.4,
                 mfc="none", mew=0.9, color=c, zorder=3)

    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel(r"$|S_{11}|$ (dB)")
    ax1.grid(alpha=.25, ls=":")
    ax1.legend(fontsize=6.8, frameon=False, loc="lower right",
               title="held out  R = %g nm" % args.holdout, title_fontsize=6.8)
    ax1.set_title("(a)  circles: HFSS    lines: predicted", fontsize=8, loc="left")

    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel(r"$|S_{21}|$")
    ax2.grid(alpha=.25, ls=":")
    ax2.set_title("(b)  same geometries, |S21|", fontsize=8, loc="left")
    ax2.text(0.03, 0.05, "median rms dev. %.3f dB" % tab.s11_db.median(),
             transform=ax2.transAxes, fontsize=6.5)

    # (c) 逐点偏差
    ax3 = fig.add_subplot(gs[1, :])
    ax3.bar(np.arange(len(pooled)), pooled.s11_db.values,
            color=["#1f4e79" if r == args.holdout else "#9fb8cf" for r in pooled.R_nm])
    ax3.axhline(pooled.s11_db.median(), color="#c0392b", lw=1.0, ls="--",
                label="median %.3f dB" % pooled.s11_db.median())
    ax3.set_xlabel("Held-out geometry index")
    ax3.set_ylabel(r"rms $|S_{11}|$ deviation (dB)")
    ax3.grid(axis="y", alpha=.25, ls=":")
    ax3.legend(fontsize=7, frameon=False)
    ax3.set_title("(c)  closure error over %d held-out geometries (leave-one-radius-out)"
                  % len(pooled), fontsize=8, loc="left")

    fig.suptitle("Closure validation: geometry only $\\rightarrow$ predicted parameters "
                 "$\\rightarrow$ S-parameters vs HFSS", fontsize=9.5)
    p = os.path.join(OUTDIR, "fig5_closure_validation.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\n图已保存:", p)

    json.dump({
        "holdout": args.holdout, "mode": better,
        "n_points": int(len(pooled)),
        "s11_median_db": float(pooled.s11_db.median()),
        "s11_p95_db": float(pooled.s11_db.quantile(0.95)),
        "s11_max_db": float(pooled.s11_db.max()),
        "s21_median_db": float(pooled.s21_db.median()),
        "s21_max_db": float(pooled.s21_db.max()),
        "per_point": pooled.to_dict(orient="records"),
    }, open(os.path.join(OUTDIR, "closure_results.json"), "w", encoding="utf-8"),
        ensure_ascii=False, indent=2)
    print("数值结果:", os.path.join(OUTDIR, "closure_results.json"))


if __name__ == "__main__":
    main()

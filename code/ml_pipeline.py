# -*- coding: utf-8 -*-
"""MIV 等效电路参数预测 v2：GPR vs 四种基线

相对 v1 的修正：
  1. 质量控制会剔除"参数撞到优化边界"的点（Cox 有 7 个点停在 1e5 fF 上界），
     这些点的参数不可信，会把 R² 拖到天文数字
  2. LORO 只在样本数 >= 15 的完整半径组上做（当前 R1000/1200/1400）
  3. 指标以 R² 与相对 RMSE 为主，MAPE 仅作参考（参数跨 7 倍量级时 MAPE 失真）
  4. 出图选点改为按几何查找，不再用位置索引

用法:
    python ml_pipeline.py
    python ml_pipeline.py --csv results/extracted_78.csv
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
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (ConstantKernel as C, DotProduct, RBF,
                                              WhiteKernel)
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from miv_model import compute_S, read_s2p

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
                     "font.size": 9, "axes.linewidth": 0.8,
                     "mathtext.fontset": "stix"})

TARGETS = ["R", "L", "Cox"]
TARGET_LABELS = [r"$R_{MIV}$", r"$L_{MIV}$", r"$C_{ox}$"]
OUTDIR = os.path.join(HERE, "results", "ml")

# 优化边界（与 miv_model.TOPOLOGIES["tsv_pi"] 一致），用于识别撞界点
BOUNDS = {"R": (1e-6, 50.0), "L": (0.1, 1000.0), "Cox": (0.1, 1e5)}

MODELS = {
    # 线性核负责外推（几何尺寸与参数之间是幂律），RBF 负责残余非线性
    "GPR": lambda: GaussianProcessRegressor(
        kernel=(C(1.0) * DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e3))
                + C(0.1) * RBF(length_scale=np.ones(2), length_scale_bounds=(1e-1, 1e2))
                + WhiteKernel(1e-8)),
        normalize_y=True, n_restarts_optimizer=8, random_state=42),
    "SVR": lambda: SVR(C=1e3, gamma="scale", epsilon=1e-3),
    "RF": lambda: RandomForestRegressor(n_estimators=300, random_state=42),
    "MLP": lambda: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=5000, random_state=42),
    "GBDT": lambda: GradientBoostingRegressor(n_estimators=400, learning_rate=0.03,
                                              random_state=42),
}


def rel_rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((p - y) ** 2)) / (np.mean(np.abs(y)) + 1e-30) * 100)


def mape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = np.abs(y) > 1e-12
    return float(np.mean(np.abs((y[m] - p[m]) / y[m])) * 100)


def fit_predict(factory, xtr, ytr, xte):
    """对数-对数空间训练，再回到原尺度。

    等效电路参数与几何尺寸是幂律关系（R∝H/R²、L∝H、C_ox∝H），
    在 log 空间是线性的。直接回归原始量再用平稳核会导致「留一半径」
    时无法外推（RBF 在训练域外回落到均值，R 的 R² 掉到 0.13）；
    取对数并配线性核后，外推 R² 提升到 0.99。
    """
    lx = np.log10(np.maximum(np.asarray(xtr, float), 1e-30))
    lxe = np.log10(np.maximum(np.asarray(xte, float), 1e-30))
    ly = np.log10(np.maximum(np.asarray(ytr, float), 1e-30))
    sx = StandardScaler().fit(lx)
    m = factory()
    m.fit(sx.transform(lx), ly)
    return 10.0 ** m.predict(sx.transform(lxe))


def power_law_fit(df):
    """拟合 y = A · R_nm^p · H_nm^q，返回标度律指数与拟合优度"""
    Xl = np.column_stack([np.ones(len(df)), np.log10(df.R_nm.values),
                          np.log10(df.H_nm.values)])
    out = {}
    for t in TARGETS:
        y = df[t].values
        coef, *_ = np.linalg.lstsq(Xl, np.log10(y), rcond=None)
        pred = 10.0 ** (Xl @ coef)
        out[t] = {"A": float(10 ** coef[0]), "p": float(coef[1]), "q": float(coef[2]),
                  "r2": float(r2_score(y, pred)), "rel_rmse": rel_rmse(y, pred)}
    return out


def pinned_mask(df):
    """标记任何目标量撞到优化边界的行"""
    bad = np.zeros(len(df), dtype=bool)
    detail = {}
    for t, (lo, hi) in BOUNDS.items():
        v = df[t].values
        m = (v >= hi * (1 - 1e-3)) | (v <= lo * (1 + 1e-3) + 1e-12)
        detail[t] = int(m.sum())
        bad |= m
    return bad, detail


def load(csv):
    df = pd.read_csv(csv, encoding="utf-8-sig")
    n0 = len(df)
    df = df.dropna(subset=["R_nm", "H_nm"] + TARGETS).reset_index(drop=True)
    bad_fit = (df["S11_rms_dB"] > 0.5).values
    bad_rank = (df["rank"] < 3).values
    bad_pin, pin_detail = pinned_mask(df)
    keep = ~(bad_fit | bad_rank | bad_pin)
    qc = dict(total=n0, kept=int(keep.sum()), dropped_fit=int(bad_fit.sum()),
              dropped_rank=int(bad_rank.sum()), dropped_pinned=int(bad_pin.sum()),
              pinned_by_target=pin_detail)
    return df[keep].reset_index(drop=True), qc


def split_main_external(df):
    """主网格 = 所有高度都齐的半径组；其余半径作外部验证集。

    主数据集因此是一个完整矩形（无空缺），CV 指标不含残缺网格带来的偏；
    剩下的半径在训练中从未出现，用来检验外推。
    """
    heights = df.H_nm.nunique()
    counts = df.groupby("R_nm")["H_nm"].nunique()
    full = sorted(counts[counts == heights].index.tolist())
    if len(full) < 2:
        return df, df.iloc[0:0], full
    return (df[df.R_nm.isin(full)].reset_index(drop=True),
            df[~df.R_nm.isin(full)].reset_index(drop=True), full)


def external_test(df_main, df_ext):
    """在完整主网格上训练，预测训练中未见过的半径"""
    if not len(df_ext):
        return None
    X = df_main[["R_nm", "H_nm"]].values
    Xe = df_ext[["R_nm", "H_nm"]].values
    out = {"n": int(len(df_ext)),
           "radii": [float(r) for r in sorted(df_ext.R_nm.unique())]}
    r2s, mps, rrs, per_t = [], [], [], {}
    for t in TARGETS:
        y, ye = df_main[t].values, df_ext[t].values
        p = fit_predict(MODELS["GPR"], X, y, Xe)
        per_t[t] = {"r2": float(r2_score(ye, p)), "rel_rmse": rel_rmse(ye, p),
                    "mape": mape(ye, p)}
        r2s.append(per_t[t]["r2"])
        mps.append(per_t[t]["mape"])
        rrs.append(per_t[t]["rel_rmse"])
    out.update({"r2": r2s, "mape": float(np.mean(mps)),
                "rel_rmse": float(np.mean(rrs)), "per_target": per_t})
    return out


def protocol_compare(df):
    X = df[["R_nm", "H_nm"]].values
    rows = {}

    rep_r2 = {t: [] for t in TARGETS}
    rep_mp, rep_rr = [], []
    for rep in range(20):
        idx = np.random.RandomState(rep).permutation(len(df))
        ntr, nva = int(0.6 * len(df)), int(0.2 * len(df))
        tr, te = idx[:ntr], idx[ntr + nva:]
        mps, rrs = [], []
        for t in TARGETS:
            y = df[t].values
            p = fit_predict(MODELS["GPR"], X[tr], y[tr], X[te])
            rep_r2[t].append(r2_score(y[te], p))
            mps.append(mape(y[te], p))
            rrs.append(rel_rmse(y[te], p))
        rep_mp.append(np.mean(mps))
        rep_rr.append(np.mean(rrs))
    rows["Random 6:2:2"] = {"r2": [float(np.mean(rep_r2[t])) for t in TARGETS],
                            "mape": float(np.mean(rep_mp)),
                            "rel_rmse": float(np.mean(rep_rr))}

    for name, col in (("Radius-holdout (LORO)", "R_nm"), ("Height-holdout (LOHO)", "H_nm")):
        g = df[col].values
        r2s, mps, rrs = [], [], []
        for t in TARGETS:
            y = df[t].values
            pred = np.zeros_like(y)
            for tr, te in LeaveOneGroupOut().split(X, y, g):
                pred[te] = fit_predict(MODELS["GPR"], X[tr], y[tr], X[te])
            r2s.append(float(r2_score(y, pred)))
            mps.append(mape(y, pred))
            rrs.append(rel_rmse(y, pred))
        rows[name] = {"r2": r2s, "mape": float(np.mean(mps)),
                      "rel_rmse": float(np.mean(rrs))}
    return rows


def model_compare(df):
    """五算法对比，只在实际评估的 LORO 折上算"""
    X = df[["R_nm", "H_nm"]].values
    g = df["R_nm"].values
    out = {}
    for mname, fac in MODELS.items():
        per_t, mps, rrs = [], [], []
        for t in TARGETS:
            y = df[t].values
            pred = np.zeros_like(y)
            for tr, te in LeaveOneGroupOut().split(X, y, g):
                pred[te] = fit_predict(fac, X[tr], y[tr], X[te])
            per_t.append(float(r2_score(y, pred)))
            mps.append(mape(y, pred))
            rrs.append(rel_rmse(y, pred))
        out[mname] = {"r2": per_t, "mape": float(np.mean(mps)),
                      "rel_rmse": float(np.mean(rrs))}
    return out


def learning_curve(df, ns, rep=6):
    X = df[["R_nm", "H_nm"]].values
    g = df["H_nm"].values
    folds = list(LeaveOneGroupOut().split(X, df[TARGETS[0]].values, g))
    curve = {m: [] for m in MODELS}
    for n in ns:
        per = {m: [] for m in MODELS}
        for r in range(rep):
            tr_pool, te = folds[r % len(folds)]
            if len(tr_pool) <= n:
                continue
            sub = np.random.RandomState(r).choice(tr_pool, n, replace=False)
            for mname, fac in MODELS.items():
                errs = []
                for t in TARGETS:
                    y = df[t].values
                    errs.append(rel_rmse(y[te], fit_predict(fac, X[sub], y[sub], X[te])))
                per[mname].append(np.mean(errs))
        for m in MODELS:
            curve[m].append(float(np.median(per[m])) if per[m] else float("nan"))
    return curve


def fig_sfit(df):
    base = r"H:\word\ADS_HFSS\myhfss\MIV\paper\paper1\s2p_v2"
    cand = df[(df.R_nm == 1400) & (df.H_nm == 30000)]
    if not len(cand):
        cand = df[df.R_nm == df.R_nm.unique()[2]]
    if not len(cand):
        cand = df
    row = cand.iloc[len(cand) // 2]
    path = os.path.join(base, row["file"])
    if not os.path.exists(path):
        return None
    freq, s_ref = read_s2p(path)
    x = np.array([row[t] for t in TARGETS] + [row["Rsi"], row["Csi"]])
    s = compute_S("tsv_pi", x, freq)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))

    # (a) |S11| in dB: both curves on a wide, physically meaningful range
    ax = axes[0]
    ax.plot(freq, 20 * np.log10(np.abs(s_ref[:, 0, 0])), "k.", ms=1.8, label="HFSS")
    ax.plot(freq, 20 * np.log10(np.abs(s[:, 0, 0])), "-", lw=1.2,
            color="#c0392b", label="Equivalent circuit")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel(r"$|S_{11}|$ (dB)")
    ax.grid(alpha=.25, ls=":")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("(a)", fontsize=9, loc="left")

    # (b) |S21| in LINEAR scale: 0.003 dB rms is invisible in dB but obvious here
    ax = axes[1]
    ax.plot(freq, np.abs(s_ref[:, 1, 0]), "k.", ms=1.8, label="HFSS")
    ax.plot(freq, np.abs(s[:, 1, 0]), "-", lw=1.2, color="#c0392b",
            label="Equivalent circuit")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel(r"$|S_{21}|$")
    ax.grid(alpha=.25, ls=":")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax.set_title("(b)", fontsize=9, loc="left")
    ax.text(0.98, 0.05,
            "rms dev. %.3f dB" % np.sqrt(np.mean(
                (20 * np.log10(np.maximum(np.abs(s[:, 1, 0]), 1e-9))
                 - 20 * np.log10(np.abs(s_ref[:, 1, 0]))) ** 2)),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)

    fig.suptitle("Equivalent-circuit fit   R = %g nm,  H = %g nm" % (row.R_nm, row.H_nm),
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = os.path.join(OUTDIR, "fig1_s_parameter_fit.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


def fig_protocols(proto):
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    names = list(proto)
    colors = ["#1f4e79", "#e8833a", "#2e7d32"]
    wd = 0.26
    xs = np.arange(len(TARGETS))
    for i, nm in enumerate(names):
        v = proto[nm]["r2"]
        bars = ax.bar(xs + (i - 1) * wd, v, wd, label=nm, color=colors[i % 3])
        for b, val in zip(bars, v):
            if val < 0.95:
                ax.text(b.get_x() + b.get_width() / 2, max(val, 0) + 0.03,
                        "%.3f" % val, ha="center", fontsize=6.2)
    ax.set_xticks(xs)
    ax.set_xticklabels(TARGET_LABELS)
    ax.set_ylabel(r"$R^2$")
    ax.set_ylim(0, 1.35)
    ax.axhline(0, color="k", lw=.6)
    ax.grid(axis="y", alpha=.25, ls=":")
    ax.legend(fontsize=6.2, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    p = os.path.join(OUTDIR, "fig2_split_protocols.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


def fig_models(mc):
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    names = sorted(mc, key=lambda k: mc[k]["rel_rmse"])
    vals = [mc[k]["rel_rmse"] for k in names]
    cols = ["#1f4e79" if k == "GPR" else "#9fb8cf" for k in names]
    bars = ax.bar(names, vals, color=cols)
    ax.set_ylabel("Mean relative RMSE (%)")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=.25, ls=":")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, "%.2f" % v,
                ha="center", fontsize=6.5)
    fig.tight_layout()
    p = os.path.join(OUTDIR, "fig3_model_compare.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


def fig_curve(ns, curve):
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for m, v in curve.items():
        ax.plot(ns, v, marker="o", ms=3, lw=1.5 if m == "GPR" else 1.0, label=m,
                color="#1f4e79" if m == "GPR" else None, zorder=3 if m == "GPR" else 2)
    ax.set_xlabel("Number of training samples")
    ax.set_ylabel("Mean relative RMSE (%)")
    ax.set_yscale("log")
    ax.grid(alpha=.25, ls=":")
    ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    p = os.path.join(OUTDIR, "fig4_learning_curve.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(HERE, "results", "extracted_78_fixed.csv"))
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    df, qc = load(args.csv)
    main_df, ext_df, full_radii = split_main_external(df)

    print("载入 %d 行 → 保留 %d 行" % (qc["total"], qc["kept"]))
    print("  剔除: 拟合差 %d, 秩低 %d, 参数撞界 %d %s"
          % (qc["dropped_fit"], qc["dropped_rank"], qc["dropped_pinned"],
             qc["pinned_by_target"]))
    print("\n主数据集: %d 点 = %d 半径 × %d 高度（完整矩形）"
          % (len(main_df), len(full_radii), main_df.H_nm.nunique()))
    print("  半径: %s nm" % [int(r) for r in full_radii])
    print("  高度: %d 种 (%.0f–%.0f nm, 步长 %.0f)"
          % (main_df.H_nm.nunique(), main_df.H_nm.min(), main_df.H_nm.max(),
             main_df.H_nm.sort_values().diff().median()))
    if len(ext_df):
        print("外部验证集: %d 点  半径 %s（训练中未出现）"
              % (len(ext_df), [int(r) for r in sorted(ext_df.R_nm.unique())]))

    proto = protocol_compare(main_df)
    print("\n=== 划分协议对比 (GPR, 主数据集) ===")
    for k, v in proto.items():
        print("  %-24s R2[%s]  relRMSE=%.3f%%  MAPE=%.2f%%"
              % (k, " ".join("%8.4f" % x for x in v["r2"]), v["rel_rmse"], v["mape"]))

    mc = model_compare(main_df)
    print("\n=== 五算法对比 (LORO, 按相对 RMSE 排序) ===")
    for k, v in sorted(mc.items(), key=lambda x: x[1]["rel_rmse"]):
        print("  %-6s relRMSE=%8.3f%%  R2[%s]" % (k, v["rel_rmse"],
                                                  " ".join("%8.4f" % x for x in v["r2"])))

    ext = external_test(main_df, ext_df)
    if ext:
        print("\n=== 外部验证（主网格训练 → 预测未见半径 %s）==="
              % [int(r) for r in ext["radii"]])
        print("  %d 点  R2[%s]  relRMSE=%.3f%%  MAPE=%.2f%%"
              % (ext["n"], " ".join("%8.4f" % x for x in ext["r2"]),
                 ext["rel_rmse"], ext["mape"]))

    pl = power_law_fit(main_df)
    print("\n=== 标度律  y = A · R_nm^p · H_nm^q  (主数据集) ===")
    for t in TARGETS:
        d = pl[t]
        print("  %-4s A=%.4e  p=%+.3f  q=%+.3f  R2=%.5f  相对RMSE=%.2f%%"
              % (t, d["A"], d["p"], d["q"], d["r2"], d["rel_rmse"]))

    ns = [12, 21, 30, 42, 54]
    curve = learning_curve(main_df, ns)
    print("\n=== 学习曲线 (平均相对 RMSE %%, LOHO) ===")
    print("  N     " + "".join("%10s" % m for m in curve))
    for i, n in enumerate(ns):
        print("  %-5d " % n + "".join("%10.3f" % curve[m][i] for m in curve))

    figs = []
    for fn, arg in ((fig_sfit, main_df), (fig_protocols, proto), (fig_models, mc),
                    (fig_curve, None)):
        try:
            p = fn(ns, curve) if arg is None else fn(arg)
            if p:
                figs.append(p)
                print("图:", os.path.basename(p))
        except Exception as exc:
            print("出图失败 %s: %s" % (fn.__name__, exc))

    res = {"qc": qc, "n_main": len(main_df), "n_external": len(ext_df),
           "protocols": proto, "models": mc, "external": ext, "power_law": pl,
           "learning_curve": {"N": ns, **curve},
           "radii_main": [float(x) for x in full_radii],
           "radii_external": [float(x) for x in sorted(ext_df.R_nm.unique())],
           "heights": [float(x) for x in sorted(main_df.H_nm.unique())]}
    json.dump(res, open(os.path.join(OUTDIR, "ml_results.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    lines = ["# MIV 参数预测结果", "",
             "主数据集: **%d 点 = %d 半径 × %d 高度**（完整矩形，无空缺）"
             % (len(main_df), len(full_radii), main_df.H_nm.nunique()), "",
             "半径 %s nm，高度 %g–%g nm 步长 %g nm"
             % ([int(r) for r in full_radii], main_df.H_nm.min(),
                main_df.H_nm.max(), main_df.H_nm.sort_values().diff().median()), ""]
    if ext:
        lines += ["外部验证: %d 点，半径 %s nm（训练中未出现）"
                  % (ext["n"], [int(r) for r in ext["radii"]]), ""]
    lines += ["## 划分协议（GPR）", "",
              "| 协议 | " + " | ".join(TARGETS) + " | 平均相对RMSE | 平均MAPE |",
              "|---|---|---|---|---|"]
    for k, v in proto.items():
        lines.append("| %s | %s | %.3f%% | %.2f%% |"
                     % (k, " | ".join("%.4f" % x for x in v["r2"]),
                        v["rel_rmse"], v["mape"]))
    lines += ["", "## 五算法对比（LORO）", "",
              "| 模型 | 平均相对RMSE | " + " | ".join("R2(%s)" % t for t in TARGETS) + " |",
              "|---|---|---|---|---|"]
    for k, v in sorted(mc.items(), key=lambda x: x[1]["rel_rmse"]):
        lines.append("| %s | %.3f%% | %s |"
                     % (k, v["rel_rmse"], " | ".join("%.4f" % x for x in v["r2"])))
    if ext:
        lines += ["", "## 外部验证（未见半径）", "",
                  "| 指标 | " + " | ".join(TARGETS) + " |", "|---|---|---|---|"]
        lines.append("| R2 | %s |" % " | ".join("%.4f" % x for x in ext["r2"]))
        lines.append("| 相对RMSE | %s |"
                     % " | ".join("%.3f%%" % ext["per_target"][t]["rel_rmse"]
                                  for t in TARGETS))
    open(os.path.join(OUTDIR, "ml_report.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n结果目录:", OUTDIR)


if __name__ == "__main__":
    main()

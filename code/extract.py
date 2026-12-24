# -*- coding: utf-8 -*-
"""单文件两阶段参数提取（DE 全局 + L-BFGS-B 局部精化）+ 可辨识性分析

用法:
    python extract.py --s2p 文件.s2p
    python extract.py --s2p 文件.s2p --topology tsv_pi --save 结果.json
    python extract.py --s2p 文件.s2p --topology rlc_pi --cost legacy   # 复现旧结果
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import differential_evolution, minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from miv_model import (TOPOLOGIES, UNITS, compute_S, cost_legacy,  # noqa: E402
                       cost_normalized, fit_report, read_s2p)


def pinned_flags(x, bounds):
    flags = []
    for v, (lo, hi) in zip(x, bounds):
        if v <= lo * (1 + 1e-3) + 1e-12:
            flags.append("撞下界")
        elif v >= hi * (1 - 1e-3) - 1e-12:
            flags.append("撞上界")
        else:
            flags.append("内部")
    return flags


def identifiability(x, freq, topology, cost_fn):
    """归一化 Jacobian 奇异值谱 → 有效秩"""
    def vec(p):
        s = compute_S(topology, p, freq)
        return np.concatenate([s[:, 0, 0].real, s[:, 0, 0].imag,
                               s[:, 1, 0].real, s[:, 1, 0].imag,
                               s[:, 1, 1].real, s[:, 1, 1].imag])

    scale = np.abs(x) * 1e-4 + 1e-12
    J = np.zeros((len(vec(x)), len(x)))
    for i in range(len(x)):
        xp, xm = x.copy(), x.copy()
        xp[i] += scale[i]
        xm[i] -= scale[i]
        J[:, i] = (vec(xp) - vec(xm)) / (2 * scale[i])
    sv = np.linalg.svd(J, compute_uv=False)
    svn = sv / sv[0]
    return svn, int(np.sum(svn > 1e-6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2p", required=True)
    ap.add_argument("--topology", default="tsv_pi", choices=list(TOPOLOGIES))
    ap.add_argument("--cost", default="normalized", choices=["normalized", "legacy"])
    ap.add_argument("--popsize", type=int, default=40)
    ap.add_argument("--maxiter", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", default=None, help="结果 JSON 路径")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    names, bounds = TOPOLOGIES[args.topology]
    freq, s_ref = read_s2p(args.s2p)
    if not np.all(np.isfinite(s_ref)):
        print("[错误] 数据含 NaN/Inf，请检查文件", file=sys.stderr)
        return 2

    cost_fn = cost_normalized if args.cost == "normalized" else cost_legacy

    def f(x):
        return cost_fn(x, freq, s_ref, topology=args.topology)

    if not args.quiet:
        print("数据: %s" % os.path.basename(args.s2p))
        print("  %d 频点, %.3f–%.3f GHz" % (len(freq), freq.min(), freq.max()))
        print("  拓扑: %s   参数: %s" % (args.topology, ", ".join(names)))
        print("  代价: %s\n" % args.cost)

    t0 = time.time()
    de = differential_evolution(f, bounds=bounds, popsize=args.popsize, maxiter=args.maxiter,
                                tol=1e-8, mutation=(0.5, 1.5), recombination=0.8,
                                seed=args.seed, polish=False, disp=not args.quiet)
    loc = minimize(f, x0=de.x, args=(), method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 5000, "ftol": 1e-16})
    x = loc.x
    dt = time.time() - t0

    flags = pinned_flags(x, bounds)
    print("\n%-8s %16s %20s %8s" % ("参数", "提取值", "边界", "状态"))
    print("-" * 58)
    for nm, v, (lo, hi), fl in zip(names, x, bounds, flags):
        print("%-8s %16.6g %20s %8s" % (nm, v, "[%g, %g]" % (lo, hi), fl))
    print("\n代价 = %.6e   用时 %.1f s" % (loc.fun, dt))
    print("撞边界: %s" % ([n for n, f_ in zip(names, flags) if f_ != "内部"] or "无"))

    rep = fit_report(x, freq, s_ref, args.topology)
    print("\n拟合质量（dB）")
    for k, (rms, mx) in rep.items():
        print("  %-4s 均方根偏差 %7.3f dB   最大偏差 %7.3f dB" % (k, rms, mx))

    svn, rank = identifiability(x, freq, args.topology, cost_fn)
    print("\n可辨识性")
    print("  归一化奇异值: %s" % "  ".join("%.2e" % v for v in svn))
    print("  有效秩: %d / %d" % (rank, len(x)))

    if args.save:
        json.dump({
            "s2p": os.path.abspath(args.s2p), "topology": args.topology, "cost": args.cost,
            "freq_ghz": [float(freq.min()), float(freq.max()), int(len(freq))],
            "params": {n: float(v) for n, v in zip(names, x)},
            "units": {n: UNITS[n] for n in names},
            "bounds": {n: list(b) for n, b in zip(names, bounds)},
            "pinned": {n: fl for n, fl in zip(names, flags)},
            "cost_value": float(loc.fun), "fit_db": {k: list(v) for k, v in rep.items()},
            "singular_values": [float(v) for v in svn], "effective_rank": rank,
            "elapsed_s": dt,
        }, open(args.save, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("\n已保存:", args.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""批量提取：遍历一个目录下的 s2p，逐个做两阶段提取，结果写 CSV

用法:
    python batch_extract.py --dir ../../s2p_um --out results/extracted.csv
    python batch_extract.py --dir ... --topology tsv_pi --cost normalized --resume
    python batch_extract.py --dir ... --pattern "SG-MIV_R*_H*.s2p"

特性:
  * 从文件名解析几何（R…nm / H…nm，也支持 µm 单位标记）
  * --resume 跳过 CSV 里已完成的文件，中断可续跑
  * 每个文件同时记录拟合质量与有效秩，便于筛掉不可信的结果
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
import time

import numpy as np
from scipy.optimize import differential_evolution, minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from miv_model import (TOPOLOGIES, compute_S, cost_legacy, cost_normalized,  # noqa: E402
                       fit_report, read_s2p)

PATTERN = re.compile(r"[Rr]\s*=?\s*([\d.]+)\s*(nm|um|µm)?[_\s-]*[Hh]\s*=?\s*([\d.]+)\s*(nm|um|µm)?")
UNIT = {"nm": 1.0, "um": 1000.0, "µm": 1000.0, None: 1.0}


def parse_geom(path):
    m = PATTERN.search(os.path.basename(path))
    if not m:
        return None, None
    r = float(m.group(1)) * UNIT.get(m.group(2), 1.0)
    h = float(m.group(3)) * UNIT.get(m.group(4), 1.0)
    return r, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pattern", default="*.s2p")
    ap.add_argument("--out", required=True)
    ap.add_argument("--topology", default="tsv_pi", choices=list(TOPOLOGIES))
    ap.add_argument("--cost", default="normalized", choices=["normalized", "legacy"])
    ap.add_argument("--popsize", type=int, default=30)
    ap.add_argument("--maxiter", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    names, bounds = TOPOLOGIES[args.topology]
    cost_fn = cost_normalized if args.cost == "normalized" else cost_legacy
    files = sorted(glob.glob(os.path.join(args.dir, "**", args.pattern), recursive=True))
    if not files:
        print("未找到匹配文件:", os.path.join(args.dir, args.pattern), file=sys.stderr)
        return 2

    fields = ["file", "R_nm", "H_nm"] + names + ["cost", "S11_rms_dB", "S11_max_dB",
                                                 "S21_rms_dB", "rank", "elapsed_s"]
    done = set()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    if args.resume and os.path.exists(args.out):
        with open(args.out, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                done.add(row["file"])

    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            w.writeheader()

        for i, fp in enumerate(files, 1):
            base = os.path.basename(fp)
            if base in done:
                print("[%d/%d] 跳过（已完成）%s" % (i, len(files), base))
                continue
            r_nm, h_nm = parse_geom(fp)
            t0 = time.time()
            try:
                freq, s_ref = read_s2p(fp)
                if not np.all(np.isfinite(s_ref)):
                    raise ValueError("数据含 NaN/Inf")

                def f(x):
                    return cost_fn(x, freq, s_ref, topology=args.topology)

                de = differential_evolution(f, bounds=bounds, popsize=args.popsize,
                                            maxiter=args.maxiter, tol=1e-8, seed=args.seed,
                                            polish=False)
                loc = minimize(f, x0=de.x, args=(), method="L-BFGS-B", bounds=bounds,
                               options={"maxiter": 4000, "ftol": 1e-16})
                x = loc.x
                rep = fit_report(x, freq, s_ref, args.topology)

                # 有效秩
                def vec(p):
                    s = compute_S(args.topology, p, freq)
                    return np.concatenate([s[:, 0, 0].real, s[:, 0, 0].imag,
                                           s[:, 1, 0].real, s[:, 1, 0].imag,
                                           s[:, 1, 1].real, s[:, 1, 1].imag])
                sc = np.abs(x) * 1e-4 + 1e-12
                J = np.zeros((len(vec(x)), len(x)))
                for j in range(len(x)):
                    xp, xm = x.copy(), x.copy()
                    xp[j] += sc[j]
                    xm[j] -= sc[j]
                    J[:, j] = (vec(xp) - vec(xm)) / (2 * sc[j])
                sv = np.linalg.svd(J, compute_uv=False)
                rank = int(np.sum(sv / sv[0] > 1e-6))

                row = {"file": base, "R_nm": r_nm, "H_nm": h_nm,
                       "cost": "%.6e" % loc.fun,
                       "S11_rms_dB": "%.4f" % rep.get("S11", (np.nan,))[0],
                       "S11_max_dB": "%.4f" % rep.get("S11", (np.nan, np.nan))[1],
                       "S21_rms_dB": "%.4f" % rep.get("S21", (np.nan,))[0],
                       "rank": rank, "elapsed_s": "%.1f" % (time.time() - t0)}
                for n, v in zip(names, x):
                    row[n] = "%.6g" % v
                w.writerow(row)
                fh.flush()
                print("[%d/%d] %s  R=%s H=%s  cost=%.2e  rank=%d  %.0fs" % (
                    i, len(files), base, r_nm, h_nm, loc.fun, rank, time.time() - t0))
            except Exception as exc:
                print("[%d/%d] %s 失败: %s" % (i, len(files), base, exc), file=sys.stderr)
    print("\n结果已写入:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

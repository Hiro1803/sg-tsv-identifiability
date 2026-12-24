# -*- coding: utf-8 -*-
"""B: 公平基准——同一套对数特征、统一调参、四种协议
方法：幂律(线性/log-log)、Ridge、二次多项式Ridge、RF、GBDT、SVR、MLP、
     GPR(RBF only)、GPR(Linear+RBF，本文)
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, DotProduct, WhiteKernel, ConstantKernel as C
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

warnings.filterwarnings("ignore", category=ConvergenceWarning)
sys.stdout.reconfigure(encoding="utf-8")

BASE = r"H:\word\D\Duan\Daima\paper\Chinese\Circuit-equal1\project_v2"
OUT = r"C:\Users\13460\Documents\deepseek-harness\default-workspace\revision"
TARGETS = ["R", "L", "Cox"]

df = pd.read_csv(os.path.join(BASE, "results", "extracted_78_fixed.csv"))
X = np.log10(df[["R_nm", "H_nm"]].values.astype(float))
Y = np.log10(df[TARGETS].values.astype(float))
main = df.R_nm.isin([1000, 1200, 1400]).values
ext = ~main
print("主网格", main.sum(), "外部", ext.sum())


def rel_rmse(y, p):
    return float(np.sqrt(np.mean((p - y) ** 2)) / (np.mean(np.abs(y)) + 1e-30) * 100)


def r2(y, p):
    return float(r2_score(y, p))


# ---------------- 模型与网格 ----------------
def gp_linrbf():
    k = (C(1.0) * DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e3))
         + C(0.1) * RBF(length_scale=np.ones(2), length_scale_bounds=(1e-1, 1e3))
         + WhiteKernel(1e-8))
    return GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=8,
                                    random_state=42)


def gp_rbf():
    k = C(1.0) * RBF(length_scale=np.ones(2), length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(1e-8)
    return GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=8,
                                    random_state=42)


MODELS = {
    "PowerLaw/Linear": (make_pipeline(StandardScaler(), LinearRegression()), {}),
    "Ridge": (make_pipeline(StandardScaler(), Ridge(random_state=42)), {"ridge__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]}),
    "Poly2+Ridge": (make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                                  Ridge(random_state=42)), {"ridge__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]}),
    "RF": (RandomForestRegressor(random_state=42, n_estimators=300), {"max_depth": [None, 5, 10], "min_samples_leaf": [1, 2]}),
    "GBDT": (GradientBoostingRegressor(random_state=42), {"n_estimators": [100, 300], "learning_rate": [0.02, 0.05], "max_depth": [2, 3]}),
    "SVR": (make_pipeline(StandardScaler(), SVR()), {"svr__C": [3, 10, 30, 100, 300], "svr__gamma": ["scale", 0.1, 1.0], "svr__epsilon": [1e-3, 1e-2]}),
    "MLP": (make_pipeline(StandardScaler(), MLPRegressor(max_iter=5000, random_state=42, early_stopping=False)),
            {"mlpregressor__hidden_layer_sizes": [(32,), (64, 32)], "mlpregressor__alpha": [1e-3, 1e-1]}),
    "GPR-RBF": (make_pipeline(StandardScaler(), gp_rbf()), {}),
    "GPR-Lin+RBF": (make_pipeline(StandardScaler(), gp_linrbf()), {}),
}

# ---------------- 调参（在主网格上用 5 折 KFold，按三目标平均 R²） ----------------
tuned = {}
Xm, Ym = X[main], Y[main]
kf = KFold(5, shuffle=True, random_state=0)
for name, (mdl, grid) in MODELS.items():
    if not grid:
        tuned[name] = {}; continue
    score_sum = None; best = None; best_score = -np.inf; best_params = {}
    for t in range(3):
        gs = GridSearchCV(mdl, grid, cv=kf, scoring="r2", n_jobs=1, refit=False)
        gs.fit(Xm, Ym[:, t])
        if gs.best_score_ > best_score:
            best_score = gs.best_score_; best_params = gs.best_params_
    tuned[name] = best_params
    print("  调参 %-14s → %s (r2=%.3f)" % (name, best_params, best_score))


def build(name):
    mdl, _ = MODELS[name]
    par = tuned[name]
    if par:
        def _wrap():
            import copy
            m = copy.deepcopy(mdl)
            m.set_params(**par)
            return m
        return _wrap
    import copy
    return lambda: copy.deepcopy(mdl)


# ---------------- 协议 ----------------
def metric(y_log, p_log):
    y = 10.0 ** np.asarray(y_log)
    p = 10.0 ** np.asarray(p_log)
    return {"rel_rmse": rel_rmse(y, p), "r2": r2(y, p)}


results = {}
# LORO（3 折）与 LOHO（21 折）：LeaveOneGroupOut 等价手写
for proto, col in (("LORO", "R_nm"), ("LOHO", "H_nm")):
    g = df[col].values
    res = {}
    for name in MODELS:
        pred = np.zeros_like(Y)
        for gv in np.unique(g[main]):
            tr = main & (g != gv)
            te = main & (g == gv)
            f = build(name)
            for t in range(3):
                m = f(); m.fit(X[tr], Y[tr, t]); pred[te, t] = m.predict(X[te])
        # 只统计主网格
        res[name] = {
            "per_target": [metric(Y[main, t], pred[main, t]) for t in range(3)],
            "mean_rel_rmse": float(np.mean([metric(Y[main, t], pred[main, t])["rel_rmse"] for t in range(3)])),
        }
    results[proto] = res
    print("\n", proto)
    for name, v in sorted(res.items(), key=lambda kv: kv[1]["mean_rel_rmse"]):
        print("   %-15s  mean relRMSE %8.3f%%   R² %s" % (
            name, v["mean_rel_rmse"], np.round([x["r2"] for x in v["per_target"]], 4).tolist()))

# Random 6:2:2 × 20
rng = np.random.RandomState(0)
rep = []
for r in range(20):
    idx = np.where(main)[0]
    perm = rng.permutation(idx)
    ntr = int(0.6 * len(perm))
    tr, te = perm[:ntr], perm[ntr:]
    for name in MODELS:
        f = build(name)
        pred = np.zeros_like(Y[te])
        for t in range(3):
            m = f(); m.fit(X[tr], Y[tr, t]); pred[:, t] = m.predict(X[te])
        rep.append({"model": name, "r": r,
                    "rel_rmse": [metric(Y[te, t], pred[:, t])["rel_rmse"] for t in range(3)]})
rd = pd.DataFrame(rep)
print("\nRandom 6:2:2 (20 次)")
for name in MODELS:
    v = rd[rd.model == name]
    print("   %-15s %8.3f%% ± %.3f" % (name, np.mean([np.mean(x) for x in v.rel_rmse]),
                                        np.std([np.mean(x) for x in v.rel_rmse])))
results["Random 6:2:2"] = {
    name: {"mean_rel_rmse": float(np.mean([np.mean(x) for x in rd[rd.model == name].rel_rmse])),
           "std": float(np.std([np.mean(x) for x in rd[rd.model == name].rel_rmse]))}
    for name in MODELS}

# External
res = {}
for name in MODELS:
    f = build(name)
    pred = np.zeros_like(Y[ext])
    for t in range(3):
        m = f(); m.fit(X[main], Y[main, t]); pred[:, t] = m.predict(X[ext])
    res[name] = {"per_target": [metric(Y[ext, t], pred[:, t]) for t in range(3)],
                 "mean_rel_rmse": float(np.mean([metric(Y[ext, t], pred[:, t])["rel_rmse"] for t in range(3)]))}
results["External"] = res
print("\nExternal")
for name, v in sorted(res.items(), key=lambda kv: kv[1]["mean_rel_rmse"]):
    print("   %-15s %8.3f%%  R² %s" % (name, v["mean_rel_rmse"],
                                        np.round([x["r2"] for x in v["per_target"]], 4).tolist()))

json.dump(results, open(os.path.join(OUT, "B_fair_benchmark.json"), "w", encoding="utf-8"), indent=1)
print("\nsaved B_fair_benchmark.json")

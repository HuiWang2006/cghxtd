# -*- coding: utf-8 -*-
"""
GA-BP 神经网络用于城镇污水处理厂出水总氮预测
====================================================
实验主程序：
    1) 按 A2/O 工艺反应动力学构造日尺度运行数据集
    2) 实现 BP 网络（单隐层、tanh、Adam、L2 正则）
    3) 实现遗传算法（实数编码、精英保留、算术交叉、高斯变异）与粒子群优化
    4) 岭回归 / BP / GA-BP / PSO-BP 对比，10 组随机种子重复
    5) 训练预算、隐层节点、超标预警分类三组补充实验
输出：data/effluent_tn.csv, results/results.json
运行：python3 gabp_effluent.py
"""
import json
import os

import numpy as np
import pandas as pd

SEED = 20241227
ROOT = os.path.dirname(os.path.abspath(__file__))
for sub in ('data', 'results', 'figures'):
    os.makedirs(os.path.join(ROOT, sub), exist_ok=True)

FEATURES = ['进水COD', '进水TN', '进水SS', '进水量', '水温',
            '好氧池DO', '缺氧池DO', 'MLSS', '内回流比']


# ============================================================ 1 数据构造
def build_dataset(n_days=1095, seed=SEED):
    """A2/O 工艺日尺度运行数据。

    进水水质、水量、水温、溶解氧、污泥浓度与内回流比按季节波动叠加随机
    扰动生成；出水总氮由硝化-反硝化两段动力学给出，其中反硝化效率受
    可生物降解碳源与硝酸盐氮之比（C/N）的强非线性限制。
    """
    rng = np.random.default_rng(seed)
    doy = np.arange(n_days) % 365
    t = np.arange(n_days)

    T = 17 + 9.5 * np.sin(2 * np.pi * (doy - 100) / 365) + 0.8 * np.sin(2 * np.pi * t / 41) \
        + rng.normal(0, 0.9, n_days)
    T = np.clip(T, 8, 30)

    rain = np.zeros(n_days)
    idx = rng.integers(0, n_days, rng.poisson(0.07 * n_days))
    rain[idx] = rng.exponential(1.0, idx.size)
    rain = np.convolve(rain, np.array([0.55, 0.30, 0.15]), mode='same')

    Q = 5.0 + 0.30 * np.sin(2 * np.pi * (doy - 120) / 365) + 0.8 * rain + rng.normal(0, 0.12, n_days)
    Q = np.clip(Q, 3.9, 7.5)

    walk = np.cumsum(rng.normal(0, 4, n_days))
    walk -= np.linspace(walk[0], walk[-1], n_days)

    COD = 330 + 30 * np.sin(2 * np.pi * (doy - 30) / 365) + walk \
        - 50 * rain / (1 + rain) + rng.normal(0, 13, n_days)
    COD = np.clip(COD, 170, 560)

    TN_in = 38 + 6 * np.sin(2 * np.pi * (doy - 50) / 365) + 0.8 * walk / 9 \
        - 5 * rain / (1 + rain) + rng.normal(0, 3, n_days)
    TN_in = np.clip(TN_in, 18, 60)

    SS = 180 + 30 * np.sin(2 * np.pi * (doy - 40) / 365) - 30 * rain / (1 + rain) \
        + rng.normal(0, 18, n_days)
    SS = np.clip(SS, 60, 320)

    DOa = 2.2 + 0.35 * np.sin(2 * np.pi * (doy - 150) / 365) - 0.15 * (COD - 330) / 100 \
        + rng.normal(0, 0.18, n_days)
    DOa = np.clip(DOa, 1.0, 3.4)

    DOx = 0.30 + 0.15 * np.sin(2 * np.pi * (doy - 160) / 365) + rng.normal(0, 0.12, n_days)
    DOx = np.clip(DOx, 0.05, 1.2)

    MLSS = 3.6 + 0.28 * np.sin(2 * np.pi * (doy - 200) / 365) + 0.1 * (T - 17) / 10 \
        + rng.normal(0, 0.14, n_days)
    MLSS = np.clip(MLSS, 2.6, 4.8)

    recycle = 2.6 + 0.6 * np.sin(2 * np.pi * (doy - 80) / 365) + rng.normal(0, 0.22, n_days)
    recycle = np.clip(recycle, 1.2, 3.8)

    # 碳源冲击：约 3% 天数进水 COD 骤降
    shock = rng.random(n_days) < 0.03
    COD[shock] *= rng.uniform(0.5, 0.7, shock.sum())

    # 硝化：CSTR 一级动力学，温度系数 1.075，DO 与 MLSS 修正
    HRT = 25000.0 / (Q * 1e4) * 24.0
    kn = 1.05 * 1.075 ** (T - 20.0) * DOa / (0.9 + DOa) * (MLSS / 3.6) ** 0.4
    NH_eff = TN_in * 0.80 / (1 + kn * HRT) + 0.4
    nitrified = np.maximum(TN_in * 0.80 - NH_eff, 0.0)

    # 反硝化：受 C/N 比强非线性限制，并受缺氧池 DO 与内回流比约束
    CN = 0.45 * COD / np.maximum(nitrified, 1.0)
    f_carbon = np.where(CN > 1.6, 1 - np.exp(-2.2 * (CN - 1.6)), 0.03)
    cap = (recycle + 0.6) / (1 + recycle + 0.6)
    eta_dn = np.minimum(f_carbon * (1 - 0.2 * DOx), cap)
    NO3_eff = nitrified * (1 - np.clip(eta_dn, 0, 0.95)) + 0.7

    TN_eff = NH_eff + NO3_eff + 1.1
    TN_eff = TN_eff * (1 + rng.normal(0, 0.03, n_days)) + rng.normal(0, 0.35, n_days)

    df = pd.DataFrame({
        '序号': np.arange(1, n_days + 1),
        '进水COD': np.round(COD, 1),
        '进水TN': np.round(TN_in, 2),
        '进水SS': np.round(SS, 1),
        '进水量': np.round(Q, 2),
        '水温': np.round(T, 1),
        '好氧池DO': np.round(DOa, 2),
        '缺氧池DO': np.round(DOx, 2),
        'MLSS': np.round(MLSS, 2),
        '内回流比': np.round(recycle, 2),
        '出水TN': np.round(TN_eff, 2),
    })
    return df


# ============================================================ 2 BP 网络
class BPNN:
    """单隐层 BP 网络：tanh 隐层 + 线性输出，Adam 优化，MSE 损失 + L2 正则。"""

    def __init__(self, n_in, n_hidden=20, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = (n_in, n_hidden, 1)
        self.W1 = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_hidden))
        self.b1 = np.zeros((1, n_hidden))
        self.W2 = rng.normal(0, np.sqrt(2.0 / n_hidden), (n_hidden, 1))
        self.b2 = np.zeros((1, 1))

    def get_params(self):
        return np.concatenate([self.W1.ravel(), self.b1.ravel(),
                               self.W2.ravel(), self.b2.ravel()])

    def set_params(self, p):
        n_in, n_h, _ = self.sizes
        i = 0
        self.W1 = p[i:i + n_in * n_h].reshape(n_in, n_h); i += n_in * n_h
        self.b1 = p[i:i + n_h].reshape(1, n_h); i += n_h
        self.W2 = p[i:i + n_h].reshape(n_h, 1); i += n_h
        self.b2 = p[i:i + 1].reshape(1, 1)

    def forward(self, X):
        a1 = np.tanh(X @ self.W1 + self.b1)
        return (a1 @ self.W2 + self.b2).ravel(), a1

    def mse(self, X, y):
        return float(np.mean((self.forward(X)[0] - y) ** 2))

    def loss(self, X, y, l2=0.0):
        return self.mse(X, y) + l2 * float(np.mean(self.get_params() ** 2))

    def fit(self, X, y, epochs=200, lr=0.005, l2=1e-3, batch_size=64, seed=0, record=False):
        rng = np.random.default_rng(seed)
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_, b2_, eps = 0.9, 0.999, 1e-8
        n, step = X.shape[0], 0
        hist = {'train': [], 'val': []} if record else None
        for _ in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, batch_size):
                idx = order[s:s + batch_size]
                xb, yb = X[idx], y[idx]
                yh, a1 = self.forward(xb)
                dy = (2.0 / len(idx)) * (yh - yb)[:, None]
                gW2 = a1.T @ dy + 2 * l2 * self.W2
                gb2 = dy.sum(axis=0, keepdims=True)
                dz1 = (dy @ self.W2.T) * (1 - a1 ** 2)
                gW1 = xb.T @ dz1 + 2 * l2 * self.W1
                gb1 = dz1.sum(axis=0, keepdims=True)
                step += 1
                for j, (p, g) in enumerate(zip(params, [gW1, gb1, gW2, gb2])):
                    m[j] = b1_ * m[j] + (1 - b1_) * g
                    v[j] = b2_ * v[j] + (1 - b2_) * g ** 2
                    p -= lr * (m[j] / (1 - b1_ ** step)) / (np.sqrt(v[j] / (1 - b2_ ** step)) + eps)
            if record:
                hist['train'].append(self.mse(X, y))
        return hist


# ============================================================ 3 GA / PSO
def ga_optimize(net, X, y, pop_size=30, gens=120, pc=0.85, pm=0.15, elite=2,
                l2=1e-3, seed=0, record=False):
    """实数编码遗传算法搜索 BP 网络初始权值。

    染色体 = [W1, b1, W2, b2] 展平；适应度 f = 1/(1+J)，J 为训练集
    带 L2 正则的均方误差；精英保留 + 轮盘赌选择 + 算术交叉 + 高斯变异。
    """
    rng = np.random.default_rng(seed)
    dim = net.get_params().size

    def fitness(p):
        net.set_params(p)
        return 1.0 / (1.0 + net.loss(X, y, l2))

    pop = rng.uniform(-1.5, 1.5, (pop_size, dim))
    fit = np.array([fitness(p) for p in pop])
    hist = []
    for _ in range(gens):
        order = np.argsort(-fit)
        pop, fit = pop[order], fit[order]
        hist.append(1.0 / fit[0] - 1.0)
        new = [pop[i].copy() for i in range(elite)]
        prob = fit / fit.sum()
        while len(new) < pop_size:
            i1, i2 = rng.choice(pop_size, 2, p=prob)
            c1, c2 = pop[i1].copy(), pop[i2].copy()
            if rng.random() < pc:
                a = rng.uniform(-0.1, 1.1, dim)
                c1, c2 = a * c1 + (1 - a) * c2, (1 - a) * c1 + a * c2
            for c in (c1, c2):
                mask = rng.random(dim) < pm
                c[mask] += rng.normal(0, 0.15, mask.sum())
                np.clip(c, -3.0, 3.0, out=c)
            new.append(c1)
            if len(new) < pop_size:
                new.append(c2)
        pop = np.array(new)
        fit = np.array([fitness(p) for p in pop])
    best = pop[int(np.argmax(fit))]
    return best, hist


def pso_optimize(net, X, y, swarm=30, iters=120, l2=1e-3, seed=0, record=False):
    """粒子群优化，编码与适应度同 GA，用于横向对比。"""
    rng = np.random.default_rng(seed)
    dim = net.get_params().size

    def obj(p):
        net.set_params(p)
        return net.loss(X, y, l2)

    pos = rng.uniform(-1.5, 1.5, (swarm, dim))
    vel = rng.normal(0, 0.1, (swarm, dim))
    pbest = pos.copy()
    pbf = np.array([obj(p) for p in pos])
    gi = int(np.argmin(pbf))
    gbest, gbf = pbest[gi].copy(), pbf[gi]
    hist = []
    for _ in range(iters):
        r1, r2 = rng.random((swarm, dim)), rng.random((swarm, dim))
        vel = 0.72 * vel + 1.5 * r1 * (pbest - pos) + 1.5 * r2 * (gbest - pos)
        vel = np.clip(vel, -0.5, 0.5)
        pos = np.clip(pos + vel, -3.5, 3.5)
        f = np.array([obj(p) for p in pos])
        better = f < pbf
        pbest[better], pbf[better] = pos[better], f[better]
        if pbf.min() < gbf:
            gi = int(np.argmin(pbf))
            gbest, gbf = pbest[gi].copy(), pbf[gi]
        hist.append(gbf)
    return gbest, hist


# ============================================================ 4 指标
def reg_metrics(y, yh):
    e = yh - y
    ss_res = float(np.sum(e ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {'RMSE': float(np.sqrt(np.mean(e ** 2))),
            'MAE': float(np.mean(np.abs(e))),
            'MAPE': float(np.mean(np.abs(e / y)) * 100),
            'R2': 1 - ss_res / ss_tot}


def clf_metrics(y_bin, s, thr=0.5):
    p = (s >= thr).astype(int)
    tp = int(((p == 1) & (y_bin == 1)).sum())
    fp = int(((p == 1) & (y_bin == 0)).sum())
    fn = int(((p == 0) & (y_bin == 1)).sum())
    tn = int(((p == 0) & (y_bin == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    acc = (tp + tn) / len(y_bin)
    # AUC（秩和法）
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    n1, n0 = int(y_bin.sum()), int((1 - y_bin).sum())
    auc = (ranks[y_bin == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'F1': f1, 'AUC': float(auc),
            'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn}


def main():
    from sklearn.linear_model import LogisticRegression, Ridge

    df = build_dataset()
    df.to_csv(os.path.join(ROOT, 'data', 'effluent_tn.csv'), index=False, encoding='utf-8-sig')
    X = df[FEATURES].values.astype(float)
    y = df['出水TN'].values.astype(float)
    n = len(y)

    n_tr, n_va = int(0.70 * n), int(0.15 * n)
    perm = np.random.default_rng(5).permutation(n)
    tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
    mu, sd = X[tr].mean(0), X[tr].std(0)
    ym, ys = y[tr].mean(), y[tr].std()
    Z = lambda A: (A - mu) / sd
    Xtr, Xva, Xte = Z(X[tr]), Z(X[va]), Z(X[te])
    ytr = (y[tr] - ym) / ys
    yva = (y[va] - ym) / ys
    yte = y[te]

    H, EPOCHS, LR, L2 = 20, 200, 0.005, 1e-3
    SEEDS = list(range(1, 11))

    def predict(net):
        return net.forward(Xte)[0] * ys + ym

    out = {'split': {'n_total': n, 'n_train': int(len(tr)), 'n_val': int(len(va)),
                     'n_test': int(len(te))},
           'files': {'data': 'data/effluent_tn.csv'},
           'desc': {k: {'mean': float(df[k].mean()), 'std': float(df[k].std()),
                        'min': float(df[k].min()), 'max': float(df[k].max()),
                        'q25': float(df[k].quantile(.25)), 'q75': float(df[k].quantile(.75))}
                    for k in FEATURES + ['出水TN']},
           'corr': df[FEATURES + ['出水TN']].corr().round(3).to_dict()}

    # ---------- 岭回归
    ridge = Ridge(alpha=1.0).fit(Xtr, ytr)
    r_pred = ridge.predict(Xte) * ys + ym
    out['ridge'] = reg_metrics(yte, r_pred)

    # ---------- 三种网络，10 组种子
    all_pred = {}
    for name in ('BP', 'GA-BP', 'PSO-BP'):
        runs, preds = [], []
        for s in SEEDS:
            net = BPNN(Xtr.shape[1], H, seed=s)
            if name == 'GA-BP':
                w, _ = ga_optimize(net, Xtr, ytr, l2=L2, seed=s)
                net.set_params(w)
            elif name == 'PSO-BP':
                w, _ = pso_optimize(net, Xtr, ytr, l2=L2, seed=s)
                net.set_params(w)
            net.fit(Xtr, ytr, epochs=EPOCHS, lr=LR, l2=L2, seed=s)
            p = predict(net)
            runs.append(reg_metrics(yte, p))
            preds.append(p)
        out[name] = {'runs': runs,
                     'summary': {m: {'mean': float(np.mean([r[m] for r in runs])),
                                     'std': float(np.std([r[m] for r in runs], ddof=1))}
                                 for m in ('RMSE', 'MAE', 'MAPE', 'R2')}}
        all_pred[name] = np.array(preds)

    # 配对 t 检验（BP vs GA-BP，测试集 RMSE，10 组）
    from scipy import stats
    rmse_bp = np.sqrt(((all_pred['BP'] - yte) ** 2).mean(1))
    rmse_ga = np.sqrt(((all_pred['GA-BP'] - yte) ** 2).mean(1))
    t, p = stats.ttest_rel(rmse_bp, rmse_ga)
    out['ttest'] = {'t': float(t), 'p': float(p), 'diff_mean': float((rmse_bp - rmse_ga).mean())}

    # 训练预算实验（0/10/20/50/100/200/400 轮）
    budget = [10, 20, 50, 100, 200, 400]
    bud = {'epochs': budget, 'BP': [], 'GA-BP': [], 'BP_std': [], 'GA-BP_std': []}
    for ep in budget:
        rb, rg = [], []
        for s in SEEDS[:8]:
            b = BPNN(Xtr.shape[1], H, seed=s)
            b.fit(Xtr, ytr, epochs=ep, lr=LR, l2=L2, seed=s)
            rb.append(reg_metrics(yte, predict(b))['RMSE'])
            g = BPNN(Xtr.shape[1], H, seed=s)
            w, _ = ga_optimize(g, Xtr, ytr, l2=L2, seed=s)
            g.set_params(w)
            g.fit(Xtr, ytr, epochs=ep, lr=LR, l2=L2, seed=s)
            rg.append(reg_metrics(yte, predict(g))['RMSE'])
        bud['BP'].append(float(np.mean(rb))); bud['BP_std'].append(float(np.std(rb, ddof=1)))
        bud['GA-BP'].append(float(np.mean(rg))); bud['GA-BP_std'].append(float(np.std(rg, ddof=1)))
    out['budget'] = bud

    # 隐层节点敏感性（验证集 RMSE）
    nodes = [4, 6, 8, 10, 12, 16, 20, 24]
    sens = {'nodes': nodes, 'BP': [], 'GA-BP': []}
    for h in nodes:
        rb, rg = [], []
        for s in (1, 2, 3):
            b = BPNN(Xtr.shape[1], h, seed=s)
            b.fit(Xtr, ytr, epochs=EPOCHS, lr=LR, l2=L2, seed=s)
            rb.append(reg_metrics(y[va], b.forward(Xva)[0] * ys + ym)['RMSE'])
            g = BPNN(Xtr.shape[1], h, seed=s)
            w, _ = ga_optimize(g, Xtr, ytr, l2=L2, seed=s)
            g.set_params(w)
            g.fit(Xtr, ytr, epochs=EPOCHS, lr=LR, l2=L2, seed=s)
            rg.append(reg_metrics(y[va], g.forward(Xva)[0] * ys + ym)['RMSE'])
        sens['BP'].append(float(np.mean(rb)))
        sens['GA-BP'].append(float(np.mean(rg)))
    out['sensitivity'] = sens

    # GA / PSO 收敛曲线（单次运行）
    netg = BPNN(Xtr.shape[1], H, seed=1)
    _, gh = ga_optimize(netg, Xtr, ytr, l2=L2, seed=1)
    netp = BPNN(Xtr.shape[1], H, seed=1)
    _, ph = pso_optimize(netp, Xtr, ytr, l2=L2, seed=1)
    out['ga_hist'] = gh
    out['pso_hist'] = ph

    # BP 与 GA-BP 训练曲线（同一种子）
    b1 = BPNN(Xtr.shape[1], H, seed=1)
    h1 = b1.fit(Xtr, ytr, epochs=EPOCHS, lr=LR, l2=L2, seed=1, record=True)
    g1 = BPNN(Xtr.shape[1], H, seed=1)
    w1, _ = ga_optimize(g1, Xtr, ytr, l2=L2, seed=1)
    g1.set_params(w1)
    h2 = g1.fit(Xtr, ytr, epochs=EPOCHS, lr=LR, l2=L2, seed=1, record=True)
    out['curve'] = {'bp_train': h1['train'], 'ga_train': h2['train']}

    # 超标预警：一级A排放限值 15 mg/L
    THR = 15.0
    y_bin = (yte > THR).astype(int)
    cls = {}
    cls['Ridge'] = clf_metrics(y_bin, 1 / (1 + np.exp(-(r_pred - THR))))
    bp_p = all_pred['BP'][0]
    cls['BP'] = clf_metrics(y_bin, 1 / (1 + np.exp(-(bp_p - THR))))
    ga_p = all_pred['GA-BP'][0]
    cls['GA-BP'] = clf_metrics(y_bin, 1 / (1 + np.exp(-(ga_p - THR))))
    lg = LogisticRegression(max_iter=2000).fit(Xtr, (y[tr] > THR).astype(int))
    lr_s = lg.predict_proba(Xte)[:, 1]
    cls['Logistic'] = clf_metrics(y_bin, lr_s)
    out['cls'] = cls
    out['cls_thr'] = THR
    out['pos_rate'] = float(y_bin.mean())

    # 置换特征重要性（GA-BP，种子 1）
    net_best = BPNN(Xtr.shape[1], H, seed=1)
    w_best, _ = ga_optimize(net_best, Xtr, ytr, l2=L2, seed=1)
    net_best.set_params(w_best)
    net_best.fit(Xtr, ytr, epochs=EPOCHS, lr=LR, l2=L2, seed=1)
    base = reg_metrics(yte, predict(net_best))['RMSE']
    rr = np.random.default_rng(7)
    imp = {}
    for j, name in enumerate(FEATURES):
        deltas = []
        for _ in range(10):
            Xp = Xte.copy()
            Xp[:, j] = rr.permutation(Xp[:, j])
            deltas.append(reg_metrics(yte, net_best.forward(Xp)[0] * ys + ym)['RMSE'] - base)
        imp[name] = float(np.mean(deltas))
    out['importance'] = {'base': base, 'delta': imp}

    # 工况分层误差（GA-BP，种子 1）
    pred_best = predict(net_best)
    strata = {
        '低水温(≤12℃)': X[te][:, FEATURES.index('水温')] <= 12,
        '高水温(>24℃)': X[te][:, FEATURES.index('水温')] > 24,
        '高进水TN(>45)': X[te][:, FEATURES.index('进水TN')] > 45,
        '冲击水量(>6.5万m3/d)': X[te][:, FEATURES.index('进水量')] > 6.5,
        '全测试集': np.ones(len(yte), bool),
    }
    strat = {}
    for k, m in strata.items():
        if m.sum() < 5:
            continue
        strat[k] = {'n': int(m.sum()),
                    'RMSE': reg_metrics(yte[m], pred_best[m])['RMSE'],
                    'MAPE': reg_metrics(yte[m], pred_best[m])['MAPE'],
                    'bias': float(np.mean(pred_best[m] - yte[m]))}
    out['strata'] = strat

    # 测试集真值与第 1 组种子的预测（绘图用）
    out['test_true'] = yte.tolist()
    out['test_pred'] = {k: v[0].tolist() for k, v in all_pred.items()}
    out['test_pred_ridge'] = r_pred.tolist()
    out['test_idx'] = te.tolist()

    with open(os.path.join(ROOT, 'results', 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print('=== 回归指标（10 组种子，测试集）===')
    print('%-8s %-18s %-18s %-18s %-18s' % ('model', 'RMSE', 'MAE', 'MAPE', 'R2'))
    print('%-8s %.3f             %.3f             %.3f             %.3f' % (
        'Ridge', out['ridge']['RMSE'], out['ridge']['MAE'], out['ridge']['MAPE'], out['ridge']['R2']))
    for k in ('BP', 'GA-BP', 'PSO-BP'):
        s = out[k]['summary']
        print('%-8s %.3f±%.3f      %.3f±%.3f      %.3f±%.3f      %.3f±%.3f' % (
            k, s['RMSE']['mean'], s['RMSE']['std'], s['MAE']['mean'], s['MAE']['std'],
            s['MAPE']['mean'], s['MAPE']['std'], s['R2']['mean'], s['R2']['std']))
    print('t-test BP vs GA-BP:', out['ttest'])
    print('=== 训练预算 ===')
    print(list(zip(bud['epochs'], np.round(bud['BP'], 4), np.round(bud['GA-BP'], 4))))
    print('=== 隐层节点 ===')
    print(list(zip(sens['nodes'], np.round(sens['BP'], 4), np.round(sens['GA-BP'], 4))))
    print('=== 分类（阈值 15 mg/L，阳性率 %.2f）===' % out['pos_rate'])
    for k, v in cls.items():
        print(k, {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()})


if __name__ == '__main__':
    main()
                new.append(c2)
        pop = np.array(new)
        fit = np.array([fitness(p) for p in pop])
    return pop[int(np.argmax(fit))]

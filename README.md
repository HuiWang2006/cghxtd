class BPNN:
    """单隐层 BP 网络：tanh 隐层 + 线性输出，Adam 优化，MSE + L2"""
    def __init__(self, n_in, n_hidden=20, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = (n_in, n_hidden, 1)
        self.W1 = rng.normal(0, np.sqrt(2.0/n_in), (n_in, n_hidden))
        self.b1 = np.zeros((1, n_hidden))
        self.W2 = rng.normal(0, np.sqrt(2.0/n_hidden), (n_hidden, 1))
        self.b2 = np.zeros((1, 1))

    def forward(self, X):
        a1 = np.tanh(X @ self.W1 + self.b1)
        return (a1 @ self.W2 + self.b2).ravel(), a1

    def fit(self, X, y, epochs=200, lr=0.005, l2=1e-3,
            batch_size=64, seed=0):
        rng = np.random.default_rng(seed)
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_, b2_, eps = 0.9, 0.999, 1e-8
        n, step = X.shape[0], 0
        for _ in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, batch_size):
                idx = order[s:s+batch_size]
                xb, yb = X[idx], y[idx]
                yh, a1 = self.forward(xb)
                dy = (2.0/len(idx)) * (yh - yb)[:, None]
                gW2 = a1.T @ dy + 2*l2*self.W2
                gb2 = dy.sum(axis=0, keepdims=True)
                dz1 = (dy @ self.W2.T) * (1 - a1**2)
                gW1 = xb.T @ dz1 + 2*l2*self.W1
                gb1 = dz1.sum(axis=0, keepdims=True)
                step += 1
                for j, (p, g) in enumerate(zip(params, [gW1, gb1, gW2, gb2])):
                    m[j] = b1_*m[j] + (1-b1_)*g
                    v[j] = b2_*v[j] + (1-b2_)*g**2
                    p -= lr * (m[j]/(1-b1_**step)) / \
                         (np.sqrt(v[j]/(1-b2_**step)) + eps)
def ga_optimize(net, X, y, pop_size=30, gens=120, pc=0.85,
                pm=0.15, elite=2, l2=1e-3, seed=0):
    """实数编码遗传算法搜索初始权值，适应度 f = 1/(1+J)"""
    rng = np.random.default_rng(seed)
    dim = net.get_params().size
    def fitness(p):
        net.set_params(p)
        return 1.0 / (1.0 + net.loss(X, y, l2))
    pop = rng.uniform(-1.5, 1.5, (pop_size, dim))
    fit = np.array([fitness(p) for p in pop])
    for _ in range(gens):
        order = np.argsort(-fit)
        pop, fit = pop[order], fit[order]
        new = [pop[i].copy() for i in range(elite)]
        prob = fit / fit.sum()
        while len(new) < pop_size:
            i1, i2 = rng.choice(pop_size, 2, p=prob)
            c1, c2 = pop[i1].copy(), pop[i2].copy()
            if rng.random() < pc:
                a = rng.uniform(-0.1, 1.1, dim)
                c1, c2 = a*c1 + (1-a)*c2, (1-a)*c1 + a*c2
            for c in (c1, c2):
                mask = rng.random(dim) < pm
                c[mask] += rng.normal(0, 0.15, mask.sum())
                np.clip(c, -3.0, 3.0, out=c)
            new.append(c1)
            if len(new) < pop_size:
                new.append(c2)
        pop = np.array(new)
        fit = np.array([fitness(p) for p in pop])
    return pop[int(np.argmax(fit))]

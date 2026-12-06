import numpy as np, pandas as pd, pytest
from ppo import *


def numeric_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'])
    for _ in it:
        i = it.multi_index
        old = x[i]; x[i] = old + eps; fp = f(); x[i] = old - eps; fm = f(); x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def test_mlp_backward_matches_numerical_gradients():
    rng = np.random.default_rng(0)
    net = MLP([5, 7, 6, 1], rng, out_std=1.0)
    X, w = rng.normal(size=(9, 5)), rng.normal(size=9)
    net.forward(X)
    grads = net.backward(w)
    for p, g in zip(net.p, grads):
        num = numeric_grad(lambda: float((net.forward(X) * w).sum()), p)
        assert np.allclose(g, num, atol=1e-6), (p.shape, np.abs(g - num).max())


def test_policy_loss_gradient_matches_numerical_gradient():
    rng = np.random.default_rng(1)
    z = rng.normal(size=40) * 1.5
    a = rng.integers(0, 2, 40).astype(float)
    logp_old = np.where(a == 1, -softplus(-z), -softplus(z)) + rng.normal(0, 0.12, 40)   # ratios around 1, some clipped
    adv = rng.normal(size=40)
    _, dz, _ = policy_loss_grad(z, a, logp_old, adv, 0.2, 0.05)
    num = numeric_grad(lambda: policy_loss_grad(z, a, logp_old, adv, 0.2, 0.05)[0], z)
    assert np.allclose(dz, num, atol=1e-6)


def test_clipping_blocks_the_gradient_outside_the_trust_region():
    z = np.array([0.0]); a = np.array([1.0])
    logp_old = np.array([np.log(0.5) - 1.0])                  # ratio = e^1 = 2.7 > 1.2 with positive advantage
    _, dz, _ = policy_loss_grad(z, a, logp_old, np.array([1.0]), 0.2, 0.0)
    assert dz[0] == 0.0
    _, dz, _ = policy_loss_grad(z, a, logp_old, np.array([-1.0]), 0.2, 0.0)   # negative advantage: gradient still flows
    assert dz[0] != 0.0


def test_gae_special_cases():
    rew = np.array([[0.0, 0.0, -1.0, 0.0]]); tau = np.array([2])            # episode ends at step 2, step 3 is padding
    val = np.array([[0.3, -0.2, -0.5, 9.0]])
    mc = gae(rew, val, tau, lam=1.0)[0]                                      # lambda = 1: Monte Carlo return minus value
    assert np.allclose(mc[:3], [-1 - 0.3, -1 + 0.2, -1 + 0.5]) and mc[3] == 0.0
    td = gae(rew, val, tau, lam=0.0)[0]                                      # lambda = 0: one-step TD error
    assert np.allclose(td[:3], [0 + (-0.2) - 0.3, 0 + (-0.5) + 0.2, -1 + 0.5])


def make_set(n=400, hr_frac=0.25, noise=0.0, seed=0):
    """Toy events: a feature x that is high for dangerous events (plus noise); maneuver fuel 10 g at the first CDM."""
    rng = np.random.default_rng(seed)
    X, fuel, starts, lens, hr = [], [], [], [], []
    for _ in range(n):
        h = int(rng.random() < hr_frac); L = 3
        x = (1.0 if h else -1.0) + noise * rng.normal()
        starts.append(len(X)); lens.append(L); hr.append(h)
        for k in range(L):
            X.append([x, k / 3.0]); fuel.append(10.0 + 5.0 * k)
    return EventSet(np.array(X), np.array(fuel), starts, lens, hr, t=np.zeros(len(X)))


def test_rollout_matches_the_exact_stopping_distribution():
    es = make_set(60)
    rng = np.random.default_rng(0)
    actor = MLP([2, 8, 1], rng, out_std=1.0, out_bias=-1.0)
    pi = np.zeros((len(es.lens), es.K)); pi[es.mask] = probs_all(actor, es)
    ev = np.arange(len(es.lens)).repeat(300)
    ro = rollout(actor, es, ev, np.random.default_rng(5))
    never_exact = np.prod(1 - pi, axis=1)
    never_emp = (~ro['has']).reshape(len(es.lens), 300).mean(1)
    assert np.abs(never_exact - never_emp).max() < 0.1
    em = expected_metrics(actor, es)
    emp_fuel = -(ro['rew'].sum(1) * FUEL_SCALE_G).mean()
    assert abs(em['fuel_per_event_g'] - emp_fuel) < 0.5


def test_penalty_ppo_learns_the_obvious_policy():
    es = make_set()
    out = train_ppo(es, mode='penalty', penalty=5.0, n_iters=150, batch_pos=60, batch_neg=60, seed=0)
    m = expected_metrics(out['actor'], es)
    assert m['missed_pct'] < 5.0                       # maneuvers on dangerous events
    assert m['maneuver_pct'] < 45.0                    # and mostly waits on safe ones (25% are dangerous)


def test_lagrangian_ppo_drives_the_missed_rate_to_the_budget():
    es = make_set(n=600, noise=1.2, seed=3)            # noisy signal: a real trade-off between fuel and misses
    out = train_ppo(es, mode='lagrangian', budget=0.10, n_iters=500, batch_pos=80, batch_neg=80, seed=1, lam_init=0.5)
    tail = out['log'].tail(100)
    assert 0.03 < tail.miss_ema.mean() < 0.20          # close to the 10% budget
    assert tail.lam.mean() > 0.0                       # the multiplier is active
    loose = train_ppo(es, mode='lagrangian', budget=0.30, n_iters=500, batch_pos=80, batch_neg=80, seed=1, lam_init=0.5)
    assert loose['log'].tail(100).miss_ema.mean() > tail.miss_ema.mean() + 0.05      # a looser budget gives more misses
    assert loose['log'].tail(100).fuel_per_event_g.mean() < tail.fuel_per_event_g.mean()   # and uses less fuel


def test_evaluation_helpers_agree():
    es = make_set(50)
    out = train_ppo(es, mode='penalty', penalty=3.0, n_iters=30, batch_pos=30, batch_neg=30, seed=2)
    df = greedy_df(out['actor'], es)
    assert len(df) == 50 and set(df.columns) >= {'event_id', 'high_risk', 'maneuvered', 'fuel_g'}
    m = expected_metrics(out['actor'], es)
    assert 0 <= m['missed_pct'] <= 100 and 0 <= m['maneuver_pct'] <= 100


def test_pid_lagrangian_settles_on_the_budget_without_oscillating():
    es = make_set(n=600, noise=1.2, seed=3)
    for budget in [0.10, 0.30]:
        out = train_ppo(es, mode='lagrangian', budget=budget, dual='pid', n_iters=500, batch_pos=80, batch_neg=80,
                        seed=0, lam_init=0.5)
        tail = out['log'].tail(100)
        assert abs(tail.miss_ema.mean() - budget) < 0.06
        assert tail.lam.std() < 0.2

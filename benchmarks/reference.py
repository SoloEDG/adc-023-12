"""Direct-training reference: the pre-optimization learner, kept verbatim.

This module exists only so the benchmark can compare the shipped learner with
the same-semantic direct implementation it replaced. It preserves the original
three-pass-per-fragment structure: a replay pass, a reverse pass that re-runs
the recurrent cell to recover action probabilities, and a third replay inside
``frozen_loss``. Nothing here should be imported by the engine.
"""
import math
from arl.model import Policy
from arl.correction import weights
from arl.targets import construct


def replay(policy, fragment):
    h = fragment.hidden
    states, previous, probabilities, values = [], [], [], []
    for row in fragment.rows:
        previous.append(h)
        h, logp, v = policy.logp(row.observation, h, row.action)
        states.append(h); probabilities.append(logp); values.append(v)
    bootstrap = policy.forward(fragment.rows[-1].next_observation, h)[2]
    return tuple(states), tuple(previous), tuple(probabilities), tuple(values), bootstrap


def frozen_loss(policy, fragment, target, advantage):
    _, _, logp, values, _ = replay(policy, fragment)
    n = len(values)
    return math.fsum(-lp * a + 0.5 * (v - y) ** 2
                     for lp, a, v, y in zip(logp, advantage, values, target)) / n


def evaluate(policy, fragment):
    if fragment.version > policy.version:
        raise ValueError('future behavior version')
    hs, prev, logp, values, bootstrap = replay(policy, fragment)
    rho, c = weights(logp, tuple(r.behavior_logp for r in fragment.rows))
    ys, adv = construct(fragment.rows, values, bootstrap, rho, c)
    g = [0.0] * 7
    carry = 0.0
    wx, wh, b, wp, bp, wv, bv = policy.theta
    for i in range(len(hs) - 1, -1, -1):
        row = fragment.rows[i]; h = hs[i]
        p = policy.forward(row.observation, prev[i])[1]
        dz = (p - row.action) * adv[i]
        dv = values[i] - ys[i]
        g[3] += dz * h; g[4] += dz; g[5] += dv * h; g[6] += dv
        dh = dz * wp + dv * wv + carry
        da = dh * (1 - h * h)
        g[0] += da * row.observation; g[1] += da * prev[i]; g[2] += da
        carry = da * wh
    n = len(hs)
    return _Result(frozen_loss(policy, fragment, ys, adv),
                   tuple(v / n for v in g), ys, adv, n)


class _Result:
    __slots__ = ('loss', 'gradient', 'targets', 'advantages', 'count')

    def __init__(self, loss, gradient, targets, advantages, count):
        self.loss = loss; self.gradient = gradient; self.targets = targets
        self.advantages = advantages; self.count = count


class _State:
    __slots__ = ('policy', 'momentum', 'step')

    def __init__(self, policy, momentum, step):
        self.policy = policy; self.momentum = momentum; self.step = step


def update(state, fragments, lr=0.01, beta=0.9):
    if not fragments or not 0 <= beta < 1 or lr <= 0:
        raise ValueError('invalid update')
    results = tuple(evaluate(state.policy, f) for f in fragments)
    n = sum(r.count for r in results)
    gradient = tuple(math.fsum(r.gradient[j] * r.count for r in results) / n
                     for j in range(7))
    momentum = tuple(beta * m + g for m, g in zip(state.momentum, gradient))
    theta = tuple(w - lr * m for w, m in zip(state.policy.theta, momentum))
    new = _State(Policy(state.policy.version + 1, theta), momentum, state.step + 1)
    return new, results

"""Fixed-target actor/value loss, analytic recurrent reverse pass and momentum."""
from dataclasses import dataclass
import math
from .model import Policy
from .fragments import replay

@dataclass(frozen=True)
class TrainState:
    policy: Policy = Policy()
    momentum: tuple = (0.0,) * 7
    step: int = 0

@dataclass(frozen=True)
class Result:
    loss: float
    gradient: tuple
    targets: tuple
    advantages: tuple
    count: int


def frozen_loss(policy, fragment, target, advantage):
    _,_,logp,values,_ = replay(policy,fragment)
    n=len(values)
    return math.fsum(-lp*a+0.5*(v-y)**2 for lp,a,v,y in zip(logp,advantage,values,target))/n


def trace(policy, fragment):
    """The single recurrent forward pass over one fragment.

    Returns hidden states, action probabilities, fixed-target log
    probabilities, values, and the bootstrap value from the fragment's own last
    next observation. The entry hidden state is supplied by the fragment and is
    never re-derived from an episode start.
    """
    rows = fragment.rows
    n = len(rows)
    wx, wh, bias, wp, bp, wv, bv = policy.theta
    tanh = math.tanh; exp = math.exp; log1p = math.log1p
    hs = [0.0] * n
    ps = [0.0] * n
    logps = [0.0] * n
    values = [0.0] * n
    h = fragment.hidden
    for i in range(n):
        row = rows[i]
        h = tanh(wx * row.observation + wh * h + bias)
        z = wp * h + bp
        if z >= 0:
            normaliser = 1 + exp(-z)
            ps[i] = 1 / normaliser
        else:
            normaliser = 1 + exp(z)
            ps[i] = exp(z) / normaliser
        logps[i] = -max(z, 0) - log1p(exp(-abs(z))) + row.action * z
        hs[i] = h; values[i] = wv * h + bv
    last = rows[-1]
    bootstrap = wv * tanh(wx * last.next_observation + wh * h + bias) + bv
    return hs, ps, logps, values, bootstrap


def evaluate(policy, fragment, gamma=0.97):
    """One fragment: one recurrent forward pass, one fused reverse pass.

    Correction (rho/trace caps of 1), fragment-local target construction, loss
    terms and the gradient all consume the trace from :func:`trace`, so a
    fragment is never replayed a second or third time and the reverse pass never
    re-runs the cell to recover probabilities. The fragment still ends at its own
    last row, and terminated versus truncated boundaries are still interpreted
    as before (terminated zeroes the discount and suppresses successor value;
    truncated keeps the discount toward the final observation).
    """
    if fragment.version > policy.version:
        raise ValueError('future behavior version')
    if not 0 <= gamma <= 1:
        raise ValueError('invalid targets')
    rows = fragment.rows
    n = len(rows)
    theta = policy.theta
    wp, wv = theta[3], theta[5]
    wh = theta[1]
    exp = math.exp
    hidden = fragment.hidden
    hs, ps, logps, values, bootstrap = trace(policy, fragment)

    targets = [0.0] * n
    advantages = [0.0] * n
    terms = [0.0] * n
    g0 = g1 = g2 = g3 = g4 = g5 = g6 = 0.0
    carry = 0.0
    next_target = bootstrap
    for i in range(n - 1, -1, -1):
        row = rows[i]
        ratio = exp(logps[i] - row.behavior_logp)
        rho = ratio if ratio < 1.0 else 1.0          # rho cap 1
        trace_cap = rho                              # trace cap 1
        discount = 0.0 if row.terminated else gamma
        vi = values[i]
        next_value = values[i + 1] if i + 1 < n else bootstrap
        delta = rho * (row.reward + discount * next_value - vi)
        target = vi + delta + discount * trace_cap * (next_target - next_value)
        advantage = rho * (row.reward + discount * next_target - vi)
        targets[i] = target
        advantages[i] = advantage
        next_target = target
        terms[i] = -logps[i] * advantage + 0.5 * (vi - target) ** 2
        hi = hs[i]
        dz = (ps[i] - row.action) * advantage
        dv = vi - target
        g3 += dz * hi; g4 += dz; g5 += dv * hi; g6 += dv
        dh = dz * wp + dv * wv + carry
        da = dh * (1 - hi * hi)
        prev = hidden if i == 0 else hs[i - 1]
        g0 += da * row.observation; g1 += da * prev; g2 += da
        carry = da * wh
    return Result(math.fsum(terms) / n,
                  (g0/n,g1/n,g2/n,g3/n,g4/n,g5/n,g6/n),
                  tuple(targets), tuple(advantages), n)


def update(state, fragments, lr=0.01, beta=0.9):
    """One complete update for the batch: every fragment contributes once."""
    if not fragments or not 0 <= beta < 1 or lr <= 0:
        raise ValueError('invalid update')
    results=tuple(evaluate(state.policy,f) for f in fragments)
    n=sum(r.count for r in results)
    gradient=tuple(math.fsum(r.gradient[j]*r.count for r in results)/n for j in range(7))
    momentum=tuple(beta*m+g for m,g in zip(state.momentum,gradient))
    theta=tuple(w-lr*m for w,m in zip(state.policy.theta,momentum))
    new=TrainState(Policy(state.policy.version+1,theta),momentum,state.step+1)
    return new,results

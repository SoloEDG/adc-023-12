"""Trajectory ownership and fragment-local recurrent replay."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Transition:
    observation: float
    action: int
    reward: float
    next_observation: float
    terminated: bool
    truncated: bool
    behavior_logp: float

    def __post_init__(self):
        if self.action not in (0, 1) or not all(math.isfinite(x) for x in
                (self.observation, self.reward, self.next_observation, self.behavior_logp)):
            raise ValueError('invalid transition')
        if self.behavior_logp > 0 or (self.terminated and self.truncated):
            raise ValueError('invalid probability or boundary')

@dataclass(frozen=True)
class Fragment:
    actor: int
    episode: int
    start: int
    version: int
    hidden: float
    rows: tuple

    def __post_init__(self):
        object.__setattr__(self, 'rows', tuple(self.rows))
        if min(self.actor, self.episode, self.start, self.version) < 0 or not self.rows or not math.isfinite(self.hidden):
            raise ValueError('invalid fragment')
        if any(r.terminated or r.truncated for r in self.rows[:-1]):
            raise ValueError('fragment crosses reset')
        if any(a.next_observation != b.observation for a,b in zip(self.rows, self.rows[1:])):
            raise ValueError('observation gap')

    @property
    def identity(self):
        return self.actor, self.episode, self.start


def replay(policy, fragment):
    """One recurrent forward pass; previous states are the shifted state trace.

    Kept as the public inspection path (tests and callers). The training core
    lives in :func:`arl.learner.trace`, which performs the same single pass.
    """
    h = fragment.hidden
    wx, wh, b, wp, bp, wv, bv = policy.theta
    tanh = math.tanh
    exp = math.exp
    log1p = math.log1p
    states, probabilities, values = [], [], []
    for row in fragment.rows:
        h = tanh(wx * row.observation + wh * h + b)
        z = wp * h + bp
        p = 1 / (1 + exp(-z)) if z >= 0 else exp(z) / (1 + exp(z))
        probabilities.append(-max(z, 0) - log1p(exp(-abs(z))) + row.action * z)
        states.append(h)
        values.append(wv * h + bv)
    last = fragment.rows[-1]
    bootstrap = wv * tanh(wx * last.next_observation + wh * h + b) + bv
    return (tuple(states), (fragment.hidden,) + tuple(states[:-1]),
            tuple(probabilities), tuple(values), bootstrap)

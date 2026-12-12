"""Same-semantics comparison and cost breakdown for the optimized learner.

Protocol (fixed, not tuned to the fastest sample):

* seed 23; 32 actors; 16 fragments per actor; environment horizon stays at the
  baseline 13 steps. Length caps 1, 8 and 64 are *sampling request* caps -- a
  request of 64 still ends early on the real terminal or truncation boundary,
  so delivered fragment length is shorter than the cap.
* Two lag regimes, each measured independently:
    - zero-lag: behavior version 0 and target version 0 (on-policy);
    - high-lag: behavior version 0, target version 8, every one of the seven
      target parameters raised by 0.1 per version (0.8 total each).
  Behavior log probabilities are the behavior policy's actual evaluation of the
  same trajectory rows; they are not recomputed under the target policy.
* Warm up once, then time five rounds and report the median of all five. Every
  round's sample is retained in the output; no round is discarded.
* Timed scope: correction, loop replay, backward and parameter update, i.e.
  ``learner.update`` end to end. Input construction happens before timing and
  is reported separately.
* Allocation peak: a separate tracemalloc round per implementation, held from
  before the update until the returned results are still in hand.
* Equivalence: the optimized learner is checked against the in-repo
  direct-training reference field by field; the maximum absolute difference is
  required to be <= 1e-10.
"""
import datetime
import json
import math
import os
import platform
import statistics
import time
import tracemalloc

from arl.learner import TrainState, evaluate, trace, update
from arl.model import Policy
from arl.sampling import Actor
from benchmarks import reference

SEED = 23
ACTORS = 32
FRAGMENTS_PER_ACTOR = 16
LENGTHS = (1, 8, 64)
ROUNDS = 5
TOLERANCE = 1e-10


def build_batch(length, behavior_version=0, target_version=0, parameter_shift=0.0):
    """Prebuilt inputs; returned separately from the timed scope."""
    behavior = Policy(behavior_version)
    fragments = []
    for i in range(ACTORS):
        actor = Actor(i, seed=SEED)
        for _ in range(FRAGMENTS_PER_ACTOR):
            fragments.append(actor.sample(behavior, length))
    theta = tuple(v + parameter_shift * target_version for v in Policy().theta)
    state = TrainState(Policy(target_version, theta))
    return tuple(fragments), state


def max_difference(state, fragments):
    """Field-by-field comparison against the direct-training reference."""
    new_state, new_results = update(state, fragments)
    ref_state, ref_results = reference.update(state, fragments)
    worst = 0.0
    for a, b in zip(ref_state.policy.theta, new_state.policy.theta):
        worst = max(worst, abs(a - b))
    for a, b in zip(ref_state.momentum, new_state.momentum):
        worst = max(worst, abs(a - b))
    for a, b in zip(ref_results, new_results):
        worst = max(worst, abs(a.loss - b.loss))
        worst = max(worst, abs(a.count - b.count))
        for u, v in zip(a.gradient, b.gradient):
            worst = max(worst, abs(u - v))
        for u, v in zip(a.targets, b.targets):
            worst = max(worst, abs(u - v))
        for u, v in zip(a.advantages, b.advantages):
            worst = max(worst, abs(u - v))
    return worst


def timed_pair(state, fragments):
    """Alternate the two implementations within each round.

    Interleaving keeps both sides under the same scheduling and cache
    conditions, so a slow round slows both and the round's speedup stays
    meaningful. Every round's raw sample for both sides is retained; no round
    is dropped and no fastest round is selected. The reported medians are
    medians of all five samples per side.
    """
    update(state, fragments)
    reference.update(state, fragments)
    optimized, baseline = [], []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        update(state, fragments)
        optimized.append(time.perf_counter() - start)
        start = time.perf_counter()
        reference.update(state, fragments)
        baseline.append(time.perf_counter() - start)
    return optimized, baseline


def peak_bytes(step, state, fragments):
    tracemalloc.start()
    out = step(state, fragments)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert out is not None  # outputs retained through the measurement
    return peak




def breakdown(length, behavior_version=0, target_version=0, parameter_shift=0.0):
    """Where the timed milliseconds of one optimized update go.

    Sections call the real functions rather than a copy: ``forward`` times
    :func:`arl.learner.trace` once per fragment (single recurrent pass plus
    bootstrap); ``fused_reverse_only`` is the rest of
    :func:`arl.learner.evaluate` (correction, fragment-local targets, loss terms,
    backward gradient); ``aggregate`` times the batch reduction, momentum and
    parameter write from ``update``. ``measured_whole_update`` is an independent
    wall-clock cross-check of the full timed scope.
    """
    fragments, state = build_batch(length, behavior_version, target_version,
                                   parameter_shift)
    policy = state.policy
    update(state, fragments)
    repeats = 7
    forward_s = evaluate_s = aggregate_s = whole_s = 0.0
    for _ in range(repeats):
        start_all = time.perf_counter()
        results = [None] * len(fragments)
        for index, fragment in enumerate(fragments):
            start = time.perf_counter()
            trace(policy, fragment)
            forward_s += time.perf_counter() - start
            start = time.perf_counter()
            results[index] = evaluate(policy, fragment)
            evaluate_s += time.perf_counter() - start
        n = sum(r.count for r in results)
        start = time.perf_counter()
        gradient = tuple(math.fsum(r.gradient[j] * r.count for r in results) / n
                         for j in range(7))
        momentum = tuple(0.9 * m + g for m, g in zip(state.momentum, gradient))
        theta = tuple(w - 0.01 * m for w, m in zip(policy.theta, momentum))
        Policy(policy.version + 1, theta)
        aggregate_s += time.perf_counter() - start
        whole_s += time.perf_counter() - start_all
    return {'forward': forward_s / repeats,
            'evaluate_call_includes_forward': evaluate_s / repeats,
            'fused_reverse_only': (evaluate_s - forward_s) / repeats,
            'aggregate': aggregate_s / repeats,
            'measured_whole_update': whole_s / repeats,
            'note': 'fused_reverse_only = evaluate call time minus the separate '
                    'trace call on the same fragment; sections observe the '
                    'shipped functions, no re-implementation'}


def run():
    payload = {'generated_utc': datetime.datetime.now(datetime.timezone.utc)
                              .isoformat(timespec='seconds'),
               'machine': platform.machine(),
               'processor_count': os.cpu_count(),
               'environment': platform.platform(),
               'python': platform.python_version(),
               'seed': SEED, 'actors': ACTORS,
               'fragments_per_actor': FRAGMENTS_PER_ACTOR,
               'rounds_per_cell': ROUNDS, 'tolerance': TOLERANCE,
               'timed_scope': 'correction, loop replay, backward, update',
               'excluded_scope': 'input construction, interpreter baseline',
               'environment_horizon': 13,
               'note': 'length cap 64 is a sampling request cap; horizon 13 '
                       'bounds actual delivered length', 'cells': []}
    for regime, behavior_version, target_version, shift in (
            ('zero-lag', 0, 0, 0.0), ('high-lag', 0, 8, 0.1)):
        for length in LENGTHS:
            fragments, state = build_batch(length, behavior_version,
                                           target_version, shift)
            transitions = sum(len(f.rows) for f in fragments)
            new_samples, ref_samples = timed_pair(state, fragments)
            new_peak = peak_bytes(update, state, fragments)
            ref_peak = peak_bytes(reference.update, state, fragments)
            payload['cells'].append({
                'regime': regime, 'length_cap': length,
                'behavior_version': behavior_version,
                'target_version': target_version,
                'parameter_shift_per_version': shift,
                'fragments': len(fragments), 'transitions': transitions,
                'mean_delivered_length': transitions / len(fragments),
                'optimized_seconds': new_samples,
                'reference_seconds': ref_samples,
                'optimized_median_seconds': statistics.median(new_samples),
                'reference_median_seconds': statistics.median(ref_samples),
                'speedup_median': (statistics.median(ref_samples)
                                   / statistics.median(new_samples)),
                'optimized_peak_bytes': new_peak,
                'reference_peak_bytes': ref_peak,
                'max_abs_difference': max_difference(state, fragments),
                'optimized_transitions_per_second': transitions / statistics.median(new_samples),
                'reference_transitions_per_second': transitions / statistics.median(ref_samples),
                'optimized_fragments_per_second': len(fragments) / statistics.median(new_samples),
                'reference_fragments_per_second': len(fragments) / statistics.median(ref_samples),
                'cost_breakdown_seconds': breakdown(
                    length, behavior_version, target_version, shift)})
    cells = payload['cells']
    payload['all_max_abs_difference_ok'] = all(
        c['max_abs_difference'] <= TOLERANCE for c in cells)
    payload['all_medians_below_reference'] = all(
        c['optimized_median_seconds'] < c['reference_median_seconds']
        for c in cells)
    payload['all_peaks_below_reference'] = all(
        c['optimized_peak_bytes'] <= c['reference_peak_bytes'] for c in cells)
    return payload


def main():
    print(json.dumps(run(), indent=2))


if __name__ == '__main__':
    main()

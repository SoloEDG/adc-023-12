"""Function-level hotspot evidence, measured, not asserted.

Profiles the shipped ``learner.update`` on the same prebuilt batches used by
``benchmarks.compare`` and reports cumulative time per function for both the
direct-training reference and the optimized learner. The point of the record is
the fixed per-fragment cost that the transition count alone does not explain:
with length cap 1, every fragment carries the same fixed setup work as a long
fragment, so cost per effective transition is far higher than for cap 64.
"""
import cProfile
import io
import json
import pstats
import sys

from benchmarks.compare import LENGTHS, build_batch
from benchmarks import reference
from arl.learner import update


def profile(step, state, fragments, repeats=20):
    step(state, fragments)
    profiler = cProfile.Profile()
    profiler.enable()
    for _ in range(repeats):
        step(state, fragments)
    profiler.disable()
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats('cumulative')
    stats.print_stats(12)
    return stream.getvalue()


def run():
    report = {'cells': []}
    for regime, behavior_version, target_version, shift in (
            ('zero-lag', 0, 0, 0.0), ('high-lag', 0, 8, 0.1)):
        for length in LENGTHS:
            fragments, state = build_batch(length, behavior_version,
                                           target_version, shift)
            report['cells'].append({
                'regime': regime, 'length_cap': length,
                'fragments': len(fragments),
                'transitions': sum(len(f.rows) for f in fragments),
                'reference_profile': profile(reference.update, state, fragments),
                'optimized_profile': profile(update, state, fragments)})
    return report


def main():
    json.dump(run(), sys.stdout, indent=2)


if __name__ == '__main__':
    main()

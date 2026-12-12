.PHONY: check demo bench compare hotspots
check:
	python3 -m unittest discover -s tests -v
	python3 -m compileall -q arl

demo:
	python3 -m arl.cli

bench:
	python3 -m benchmarks.run

compare:
	python3 -m benchmarks.compare

hotspots:
	python3 -m benchmarks.hotspots

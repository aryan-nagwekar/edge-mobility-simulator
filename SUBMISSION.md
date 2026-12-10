# EC+ at Scale · Source code submission

Aryan Nagwekar, Niyam Momaya, and Dileep Kumar

Rutgers University · Cloud Computing and Big Data · Fall 2026

This archive contains the simulator, mobility and trace preprocessing, analysis and plotting modules, experiment specifications, Spark jobs, benchmark scripts, and tests.

## Quick local check

From the extracted `edge-placement-ecplus` directory, run:

```sh
python3 -m venv .venv
. .venv/bin/activate
make setup
make test
make sweep-local trace-fallback
```

The tiny sweep writes `results/tiny_E1.jsonl`. The trace command creates a synthetic dataset locally. Neither command needs the San Francisco taxi data.

## Full experiments

Use [README.md](README.md) for setup and [the experiment catalog](docs/EXPERIMENTS.md) for run commands. The [trace guide](traces/README.md) explains the separately obtained San Francisco taxi dataset and where to place it. The [Docker guide](cluster/docker/README.md) covers the course Spark environment, and the [Mac guide](cluster/mac/README.md) covers the measured single-node benchmarks.

This is a source archive. Raw taxi traces, generated run outputs, benchmark logs, and presentation media are distributed separately or regenerated from inputs. Links to generated outputs in the project documentation refer to paths created by the corresponding runs.

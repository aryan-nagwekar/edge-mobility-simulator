# Mobility-Aware Edge Placement for VR Games

Rutgers Cloud Computing and Big Data, Fall 2026. Aryan Nagwekar, Niyam Momaya and Dileep Kumar. The project reproduces and extends the edge placement study in §5 and §6.2 of [Zhang et al., EC+](https://winlab.rutgers.edu/~wuyang/papers/sec.pdf).

Phase 1 implements the discrete-time simulator, Never, Always and Myopic baselines, synthetic mobility and offline taxi preprocessing. Phase 2 adds the discounted MDP solvers, sequential heuristics and local EC+ reproduction.

## Run Phase 1 locally

Use Python 3.10 or newer for local development and trace preparation.

```sh
python3 -m venv .venv
. .venv/bin/activate
make setup
make test
make zip sweep-local trace-fallback
```

The baseline sweep writes `results/tiny_E1.jsonl`. The synthetic trace builder writes `data/processed/synthetic_random_walk/`, including its measured `summary.json`. See [trace preparation](traces/README.md) for SF and T-Drive.

To run one configuration, put a single JSON object in a file and run `python -m edgesim.cli run --config PATH`. See [experiment inputs](docs/EXPERIMENTS.md) for fields and a playback example. Both CLI commands return a nonzero exit code when a run emits an error row.

For the Python 3.5 acceptance check, start the [course Docker environment](cluster/docker/README.md) and run `make test-py35`. The Docker check runs the same Tier A plain-assert tests through pytest when available.

## Reproduce Phase 2 locally

```sh
make phase2
make test
make test-path-spaces
make test-py35
```

The Phase 2 target runs E1 and E2 serially, writes the grid7 stationary-policy validation to `results/joint_policy_validation.csv`, and produces PDF, PNG and source CSV files under `figures/`. The generated [paper comparison](analysis/compare_paper.md) records where the measured curves match the paper’s trends.

## Run Spark sweeps

Use `./scripts/reproduce_all.sh --tiny` for the nine tiny experiments. It checks course Spark Parquet results against course serial results, verifies resume and event logs, and reports differences against native Python. The [Docker guide](cluster/docker/README.md) documents shared-path staging. The [experiment catalog](docs/EXPERIMENTS.md) documents E3–E6 and preprocessing inputs.

For the native Mac fallback, see the [single-node Spark runbook](cluster/mac/README.md). Figures 1–8 and the animation can be built from completed local results with `make figs-phase4 demo`. The [results summary](analysis/results_summary.md) records the cluster-independent findings.

The final multiplayer model uses hard capacity and normalized sync. The original soft model is archived under `results/v1/`. See [v2 settings and exclusions](docs/EXPERIMENTS.md#capacity-and-synchronization-v2).

```sh
./scripts/reproduce_all.sh
./scripts/reproduce_all.sh --existing
```

The first command rebuilds local inputs, runs and figures with SF raw traces and native Java available. The second rebuilds the figures and animation from existing data. On a quiet Mac connected to AC, run `cluster/mac/run_controlled.sh` separately to collect B1–B3 and generate figures 9–11 from those measurements.

The single-node Mac measurements are final. B1 gained +0.79× from E=4 to E=8 using displayed speedups, about 0.2 P-core-equivalents per added E-core under contention. This is a system-level estimate with unpinned workers. Spark at E=1 added 2.9% wall time versus serial (1682.00 versus 1633.81 s). The anomalous E=8 rep-1 mean load of 80.5 was retained under the CV rule (1.40% wall-time CV). In this case, the macOS load average overstates the degree of sustained contention indicated by the wall times. [Figure 9](figures/fig9_mac_strong_scaling.pdf) · [Full scaling table](bench/mac_validated/speedup_table.md)

We prioritized validating the simulator over multi-node deployment: the capacity audit uncovered and fixed an allocation bug, and all heuristics were verified against the exact joint optimum. Scaling was measured on a single node (8 cores: 4 performance + 4 efficiency) with Spark standalone and 1–8 workers. The Amarel Slurm script is included but was not run.

The [final status table](FINAL_STATUS.md) tracks proposal deliverables. The [report pack](report_pack/README.md) contains figures, numbers, methods, limitations and demo notes for the team.

<!-- mac-scaling-measured:start -->
### Measured Mac scaling

The single-node B1 run at E = 8 (4P+4E cores) measured 4.57× speedup relative to the mean E = 1 time, with 57.2% efficiency. Of the 8 B1/B2 settings, 0 triggered a CV rerun and 0 finished above 10% CV. The [speedup and validity table](bench/mac_validated/speedup_table.md) includes per-trial loads. See the [load audit](bench/mac_validated/per_run_load.csv) for flags and the [per-application records](bench/mac_validated/results.csv) for task timings.
<!-- mac-scaling-measured:end -->

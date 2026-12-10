# Simulator architecture

`edgesim.topology` builds grid topologies or reads NPZ arrays. `edgesim.mobility` provides a row-stochastic AP matrix and a sampler. `edgesim.costs` creates distance-based cost matrices and computes pairwise sync and optional overload. Policies accept the same observation of the current AP and edge for every player. The simulator charges the current slot and then asks the policy for the next placement.

`edgesim.config` canonicalizes a validated run configuration into a stable ID. The serial CLI uses the same config expansion and run entry point intended for Spark. Each episode owns its random state, and a failed episode emits an error row.

`traces` runs locally on Python 3.10 or newer. The Taxi pipeline reads each cab file independently, builds an AP topology from in-bounds fixes, resamples to contiguous sessions and splits by cab. It then exports plain NumPy arrays and JSONL for Tier A. Files contain both taxi distance matrices so the simulator can report latency in hop units even when optimizing in km.

The Tier A Docker script checks syntax and runs the plain-assert acceptance checks in Python 3.5. The local suite also covers trace ingestion and episode playback.

## Discounted solvers

`edgesim.mdp` broadcasts single-player migration costs over the expected transmission and continuation cost. Single-player stationary policy evaluation solves its flattened linear system directly with NumPy. The two-player solver contracts the AP axes independently, then minimizes over the two edge actions in successive passes because migration costs are additive. It retains the joint sync and overload cost and never constructs a dense joint mobility matrix.

The simulator caches MDP solutions per process using the transition matrices, costs, discount and applicable joint state limit. Each episode records the solve time and iterations of its cached solution. The Phase 2 analysis validates the two-player stationary equations with a sparse linear solver and bounds numerical error using the Bellman residual.

## Spark execution

The driver expands unique config IDs and stages ordered buckets through `parallelize`. The interleaved layout divides solver-key groups into batches and spreads estimated work across partitions. A keyed hash layout places each solver-key and seed group deterministically. The result schema is explicit, per-slot payloads use a JSON column, and Parquet is partitioned by experiment and strategy. Config IDs are unchanged when a worker resolves relative trace paths against `--data-root`.

Processed arrays and trace splits are cached per Python worker. The benchmark logger reads completed event logs, labels the simulation stage and exports raw task durations and overheads. A Spark 2.4 job-group marker identifies the simulation stage if the RDD name was removed by SQL planning.

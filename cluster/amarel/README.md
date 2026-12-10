# Amarel standalone Spark

On the login node, check the installed modules with `module avail spark java python`. The batch job logs this check and loads any modules named by `EDGE_MODULES`. If Spark is unavailable as a module, activate a shared environment with Spark 3.5.x and Java 11/17, or PySpark 2.4.8 with Java 8 and Python 3.5–3.7. Install NumPy in the worker environment. Set `EDGE_ANALYSIS_PYTHON` to a Python ≥3.10 executable with the Tier B libraries for event and Parquet analysis.

Submit from the project directory on a shared filesystem. The batch job starts a master on the first allocated node, launches one one-core worker per node with `srun`, waits for registrations, and stops the processes it launched at exit. The project, datasets, zip archive, benchmark output and event logs must be accessible on all nodes via the same paths. Use project-relative topology paths in experiment files with the project root as the default `--data-root`.

```sh
export EDGE_PROJECT_DIR="$PWD"
export EDGE_SLURM_RUN_DIR="$SCRATCH/ecplus-slurm"
export EDGE_BENCH_DIR="$SCRATCH/ecplus-bench"
sbatch --nodes=4 "cluster/amarel/spark_standalone.slurm" "$PWD/experiments/E3.json" "$SCRATCH/ecplus/E3"
```

Queue E4–E6 similarly. Use a dedicated output path per experiment and run one writer at a time for any given Parquet directory. Resume skips all already recorded config IDs, including error rows. Keep processed datasets immutable within a sweep.

## Scaling

Run two one-executor pilots with the same workload and different seed counts. Use their measured wall-time slope to size the strong benchmark for 20–40 minutes, then confirm the final E=1 run before scheduling the remaining strong comparisons. Use a different benchmark output root if repeating a layout. The interleaved default distributes solver batches by estimated work. If event-log per-task max/median still exceeds 2, compare with `EDGE_LAYOUT=hash`, which distributes configs by solver key and seed. Keep the layout fixed across the final scaling series.

```sh
EDGE_PILOT_RUNS=500 sbatch --nodes=1 "cluster/amarel/spark_standalone.slurm" bench pilot 1
EDGE_PILOT_RUNS=1500 sbatch --nodes=1 "cluster/amarel/spark_standalone.slurm" bench pilot 1
"$EDGE_ANALYSIS_PYTHON" -m spark_jobs.benchmark_spec --template "experiments/B1.json" \
  --pilot "$EDGE_BENCH_DIR/pilot-500-r1/metrics.json" "$EDGE_BENCH_DIR/pilot-1500-r1/metrics.json" \
  --out "$EDGE_BENCH_DIR/B1-calibrated.json"
export EDGE_B1_SPEC="$EDGE_BENCH_DIR/B1-calibrated.json"
for workers in 1 2 4 8; do
  sbatch --nodes="$workers" "cluster/amarel/spark_standalone.slurm" bench strong 1 2 3
  sbatch --nodes="$workers" "cluster/amarel/spark_standalone.slurm" bench weak 1 2 3
done
sbatch --nodes=8 "cluster/amarel/spark_standalone.slurm" bench overhead 1
srun --nodes=1 --ntasks=1 --time=02:00:00 "spark_jobs/bench.sh" serial 1 1
"$EDGE_ANALYSIS_PYTHON" -m spark_jobs.collect_metrics \
  --combine "$EDGE_BENCH_DIR" --out "bench/results.csv"
```

`tasks.csv` contains successful task timing by stage and partition. `metrics.json` includes executor time, deserialization, GC, scheduler delay, shuffle, max/median task duration and the empirical per-run distribution. Weak scaling uses 400 runs per executor and overhead uses 50 runs on eight executors.

UNVERIFIED: Amarel module names, allocation policy, shared paths, worker registration, and B1–B3 performance require a project allocation. See the [Rutgers Amarel guide](https://user-guide-f4258a.gitlab.io/jobs/partitions/).

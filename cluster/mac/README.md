# Native Mac Spark benchmark

This is a single-node fallback for the Amarel benchmark. It uses native PySpark 3.5, one standalone master, and separate one-core worker JVMs on loopback. The launcher verifies Python and Java match the hardware architecture and stops at the available physical core count. Use a native Java 17 installation and the project Python environment.

```sh
export JAVA_HOME="/path/to/native/jdk/Contents/Home"
python -m cluster.mac.standalone --mode pilot --pilot-runs 120 480
python -m cluster.mac.standalone --mode weak --executors 4 --rep 1
python -m cluster.mac.standalone --mode full
```

The two one-worker pilots fit a wall-time slope and startup overhead. The default target is 1,800 seconds. The launcher writes the fixed B1 grid and calibration evidence alongside the measurements. A measured E=1 strong repetition confirms whether that grid falls in the 20–40 minute window before interpreting speedup.

The full mode runs three strong and three weak repetitions per available executor level, uses 400 weak-scaling runs per executor, runs the 50-run overhead trial at eight when supported, and records the serial baseline. Existing matching Spark repetitions are reused. Results include the exact hardware label, event-log task times, per-run quantiles and job metadata. Keep the Mac results separate from Amarel measurements.

For controlled collection, connect AC power, pause other workloads and run `cluster/mac/run_controlled.sh`. It wraps the sequential suite in `caffeinate -i`, records initial power and processes, starts each trial at one-minute load below 2.0 or after five minutes, logs actual start load, rechecks AC during each measurement, and saves new results under `bench/mac_validated/`. The launcher records the physical performance/efficiency split with `sysctl`. It measures all B1 repetitions, all B2 repetitions, the B3 overhead trial, and the serial reference. B1 task max/median values are recorded per application. Figures are updated only as each protocol is completed.

### Validity checks

The current suite writes one top-five CPU process snapshot and a one-minute load sample at each attempt's start. It samples load every 30 seconds while that attempt is running. Its per-run mean is the arithmetic mean of those samples. Each B1/B2 executor setting has three primary wall times. Wall-time CV is the sample standard deviation divided by the mean. After the primary suite, the runner repeats all three trials for a setting if CV exceeds 10%. A run whose observed mean load exceeds E + 3 is flagged for context and does not trigger a rerun. Both passes and their per-run loads are retained.

`speedup_table.csv` and `speedup_table.md` summarize the selected cohorts. B1 speedup divides the mean E=1 time by the mean time at E. B2 speedup is throughput relative to E=1. Efficiency divides the speedup by E. Figures 9–11 are generated once the primary trials and required reruns have finished. The earlier uninstrumented attempt is kept separately.

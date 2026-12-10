# Phase 1 experiments

`experiments/tiny_E1.json` is a serial smoke sweep of Never, Always and Myopic at two migration cost ratios on one clockwise grid7 lap. It exercises the baseline and timing interfaces ahead of the paper reproduction.

Experiment files have an `experiment` name, a `defaults` object and a `grid` object whose arrays expand as a Cartesian product. `seed` is the seed index, and `T` counts charged slots including the initial slot. Set `per_slot` to true to include the slot history. `cost_per_slot` sums across players before averaging over slots.

Save the following JSON as a run config after generating the synthetic fallback. Choose `trace_split` of `train` or `test` for in-sample or held-out playback. Both splits use the same training transition matrix.

```json
{
  "experiment": "phase1_synthetic_playback",
  "topology": "synthetic_random_walk",
  "topology_path": "data/processed/synthetic_random_walk/topology.npz",
  "mobility": "trace",
  "trace_split": "test",
  "strategy": "Myopic",
  "rho": 2,
  "T": 150
}
```

Single-player trace playback samples uniformly over eligible observed start slots. Multicab trace playback with synchronized windows is planned for the Phase 3 experiments.

## Phase 2 experiments

- **E1** uses the full cost and discount grid with one deterministic lap per setting and 30 biased-ring seeds. The optional JSON `cases` list overlays axes on the common Cartesian grid. Figure 1 shows all discounts, and Figure 2 draws each cost ratio’s trajectories at the default discount.
- **E2** runs seven strategies over 50 shared mobility seeds for 150 slots. Figure 3 shows per-slot cost and episode cost. The accompanying paired CSV gives differences from MDP-optimal using common paths. `tiny_E2.json` runs the same policies on one seed.
- Both sweeps save slot histories in serial JSONL. Each row records the path and policy seeds. Intervals use Student’s t across independent seeds. The deterministic lap has no sampling interval.

## Phase 3 experiments

- **E3:** both ring sizes, up to 32 players, and three migration ratios. The load-on MMLF/Random comparison uses load price 2, capacities 1 and 2, and sync prices 0.5, 2 and 5. Use `python -m analysis.e3_paired --input PATH --out results/E3_paired_ci.csv` to export each setting’s paired cost-per-slot difference and t interval. Negative differences favor MMLF.
- **E4:** report AP and edge counts, solver time and iterations. The loop ablation builds the action costs in three explicit loops and uses the same vectorized transition expectation, so it isolates the action-cost broadcast.
- **E5:** run `make traces-sf SF_RAW="data/raw/sf"` once the raw files are available. It builds directories for 8, 16 and 32 edge sites. Each summary includes the observed AP/site/session counts, transition sparsity and each split’s carry-forward fraction. For groups of cabs, uniformly sample an eligible Unix start slot and choose distinct cabs with observed sessions covering that window.
- **E6:** grid7 and the 16-site SF map, crossing the log-spaced fixed migration ratios, migration distance price and sync price. Use separate evidence for the grid and map cases.
- **B1–B3:** use the pilot, strong, weak and overhead commands in the [Amarel runbook](../cluster/amarel/README.md). Keep Docker correctness measurements separate from cluster scaling.

`experiments/E6_synthetic.json` mirrors the wide-ratio sweep on the 576-AP synthetic fallback. It uses a distinct experiment and topology label. The original SF case remains in E6.

The SF variants share the same train/test cab assignment because edge-site selection and cab splitting use independent random streams. For a completed E5 run, use `python -m analysis.e5_summary --parquet PATH` to verify the full experiment and summarize cost per slot, migrations per player and mean latency with seed-level intervals.

### Revised E5 evaluation

```sh
python -m analysis.e5_cohorts
python -m analysis.e5_revised
python -m analysis.plot_e5_sigma
```

For K=1 use the first T slots of every eligible test session and an equal random sample of eligible training sessions without replacement. For K>1 use 300 seeded groups per split, horizon and K. Each group uses one eligible Unix window and distinct cabs whose sessions cover the entire window. The saved cohorts include cab IDs and start times, and are shared across all site counts, cost settings and compared strategies.

Costs and their components are in cost units per player per slot. The paired intervals compare the same observed paths. Single-player intervals cluster sessions by cab, and multiplayer intervals quantify sampling over groups from the fixed traces. Intervals are pointwise. Sigma sensitivity uses the full E5 migration-ratio grid, and the figure shows rho=2.

Run `python -m analysis.e5_low_rho` for the matched discount comparison and direction-persistence check, and `python -m analysis.e5_occupancy` for occupancy in the uncapped SF example. The discounted score divides the discounted cost sum by the sum of weights so it remains a cost per player per discounted slot.

### Capacity and synchronization v2

The original soft-penalty, pairwise-sum outputs are preserved under `results/v1/`. The final multiplayer figures use `E3_v2.json`, `E5_v2.json`, and `E6_v2.json`, which specify hard capacity and normalization by the number of other players in the same world. Software defaults continue to accept the old soft model for reproduction.

Always, Myopic and MDP-single fill next-slot capacity in player-ID order. MMLF and Random use their own priority orders. Unassigned players' old placements still enter the sequential sync score. Undecided players count at their current edge. Decided players count at their new edge. The acting player releases its own slot for the duration of its choice. Feasible strategies also start with a per-player nearest feasible placement. Never starts on each player's nearest edge and pins the initial placement. Overflow is the fraction of slots with any edge over cap. Hard-mode overflow is reported without a soft penalty. On grid7, 16 sites at cap 1 cannot host 32 players, so those settings record Never and omit the infeasible policy comparisons.

The E5 v2 batch evaluator reuses the accepted 300 matched concurrent groups for each multiplayer cohort at both horizons and across all site counts. Its single-player discount and direction-persistence analyses are shared with the previous model because one player incurs no sync or capacity contention. E6 v2 uses the original transmission and migration grids and evaluates grid7 and the SF map with cap 1.

The controlled Mac fallback stores measurements under `bench/mac_validated/`. Figures 9 and 10 require the complete set of three repetitions per worker level. Figure 11 requires the recorded eight-worker, 50-run trial. Plotting uses elapsed seconds and the measured physical P/E core split. See the [Mac runbook](../cluster/mac/README.md).

### Occupancy verification and migration diagnostics

`python -m analysis.audit_joint_capacity` solves the cap-one, two-player grid7 extension at all nine combinations of the specified migration and sync prices. The exact score includes the initial slot, averages over uniform initial AP pairs, and evaluates Random as an equal mixture over the two decision orders. The simulation uses common paths with independent uniform order for Random.

`python -m analysis.audit_sf_capacity` verifies the non-binding limit on 100 matched groups, then measures migrations over 300 matched held-out groups per setting. A forced migration is a move for which the policy's preferred edge is full at decision time, after the acting player releases its own slot. A voluntary migration has a feasible preferred edge. A ping-pong return revisits an edge vacated in either of the previous two slots. All counts cover all players and slots.

The final Mac runs log the top five processes by CPU at launch and sample the one-minute load every 30 seconds. A wall-time CV above 10% triggers one complete three-repetition rerun after the primary B1/B2 trials. Initial and rerun data are retained. An individual run with mean load above E + 3 is flagged for context and does not trigger a rerun. The speedup table shows each run's observed mean load and any remaining CV flag.

<!-- mac-scaling-measured:start -->
### Measured Mac scaling

The single-node B1 run at E = 8 (4P+4E cores) measured 4.57× speedup relative to the mean E = 1 time, with 57.2% efficiency. Of the 8 B1/B2 settings, 0 triggered a CV rerun and 0 finished above 10% CV. The [speedup and validity table](../bench/mac_validated/speedup_table.md) includes per-trial loads. See the [load audit](../bench/mac_validated/per_run_load.csv) for flags and the [per-application records](../bench/mac_validated/results.csv) for task timings.
<!-- mac-scaling-measured:end -->

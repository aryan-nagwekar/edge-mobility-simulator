# Final proposal status

Scope is the submitted ACM-style project proposal and the final architect decisions. Status reflects delivered evidence as of December 4, 2026.

| Proposal claim or deliverable | Status | Evidence |
|---|---|---|
| Discrete-time Python/NumPy simulator, topology, mobility and cost metrics | Done | [Simulator](edgesim/simulate.py), [topology](edgesim/topology.py), [mobility](edgesim/mobility.py), [cost model](edgesim/costs.py) |
| Never, Always/nearest edge, MDP-Random and MDP-MMLF, plus Myopic and MDP-single | Done | [Policy implementations](edgesim/policies.py), [decision log](docs/DECISIONS.md) |
| Discounted value iteration and MDP-optimal where tractable | Done | [Solver](edgesim/mdp.py), [exact no-cap evaluation](results/joint_policy_validation.csv), [hard-cap joint evaluation](results/capacity_audit/grid7_joint.csv) |
| EC+ Fig. 6 reproduction | Partial | Clockwise migration and location trends match qualitatively. Thresholds and the biased-ring path differ. [Comparison](analysis/compare_paper.md), [calibration](figures/data/fig1_calibration_thresholds.csv), [biased-ring slots](figures/data/fig2_fig6d_migrations.csv) |
| EC+ Fig. 8 reproduction | Partial | Joint optimal ranks first and the coordinated heuristics beat Always and Never. [Seven-strategy summary](figures/data/fig3_episode_summary.csv), [comparison](analysis/compare_paper.md) |
| Paper's MMLF-over-Random ordering | Not done | The ordering was tested and did not reproduce. [No-cap paired result](analysis/compare_paper.md), [hard-cap paired intervals](results/v2/E3/paired_cost.csv) |
| Larger grids and more players | Done | E3 reaches 32 players in feasible settings, and E4 sizes reach 20,736 single-player states. [E3 bounds and exclusions](results/v2/E3/infeasible_settings.csv), [E3 occupancy](results/v2/E3/peak_occupancy.csv), [E4 timing](figures/data/fig6_timing_table.csv) |
| Real mobility and map-based edge placement | Done | [SF topology summaries](data/processed/sf_map_m16/summary.json), [eligible and matched cohorts](results/E5_revision/cohorts/counts.json), [held-out costs](results/v2/E5/paired_differences.csv) |
| T-Drive or synthetic fallback | Done | SF supplied the main trace evidence. Both fallback paths are implemented and the synthetic path is exercised by the tiny E5 run. [T-Drive parser](traces/parse_tdrive.py), [topology builder](traces/build_topology.py), [tiny E5 spec](experiments/tiny_E5.json) |
| Wider cost ratios | Done | [E6 parameter grid](experiments/E6_v2.json), [240-setting result table](figures/data/fig8_cost_ratio_heatmap.csv), [SF sync sensitivity](results/v2/E5/sigma_sensitivity.csv) |
| Cost per slot, migration counts and latency | Done | Latency is a hop-based model estimate in milliseconds. [Result schema and computation](edgesim/simulate.py), [SF metrics](results/v2/E5/breakdown.csv) |
| Solver wall time and convergence | Done | [Timing and iterations](figures/data/fig6_timing_table.csv), [joint solver times](results/capacity_audit/grid7_joint.csv) |
| Course Docker development and Spark parameter sweeps with Parquet | Done | All 59 tiny Parquet rows matched course serial across nine experiments. Resume added zero rows. [Spark job](spark_jobs/sweep.py), [tiny reproduction log](results/tiny_reproduction/wrapup.log), [full E6 local Spark run metadata](results/v2/E6/runs_meta/local-1796367050043.json), [E6 Parquet](results/v2/E6/parquet/) |
| 1/2/4/8 executors with wall time, speedup and Spark metrics | Changed | Final on native single-node Mac Spark standalone, with one core per worker. [Scaling table](bench/mac_validated/speedup_table.md), [event-derived metrics](bench/mac_validated/results.csv), [B1 task times](bench/mac_validated/B1_task_skew.csv) |
| Expected near-linear scaling and small-job overhead | Partial | B1 was 3.78× at four workers and 4.57× at eight. The B3 short batch took 19.59 s. [Strong scaling](figures/fig9_mac_strong_scaling.pdf), [short-sweep overhead](figures/fig11_mac_overhead.pdf) |
| Amarel or EMR deployment | Not done | Amarel was not run per the final decision. [Slurm script](cluster/amarel/spark_standalone.slurm) |
| Comparison plots, scaling curves and animated demo | Done | [Report figure pack](report_pack/figures/README.md), [animation](figures/placement_demo.gif), [demo notes](report_pack/demo.md) |
| Source code and experiment scripts | Done | [README](README.md), [experiment catalog](docs/EXPERIMENTS.md), [reproduction script](scripts/reproduce_all.sh), [experiment specs](experiments/) |
| Technical report | Not done | The team will author it. [Report materials](report_pack/README.md) |
| Classroom presentation and demonstration | Partial | Animation and 60-second talk track are ready for the team's presentation. [Demo notes](report_pack/demo.md) |

# EC+ reproduction · final model results

**No-cap reproduction.** The grid7 reproduction recovered the Figure 6 decline in migration frequency as migration became more expensive. At γ = 0.9 the first ratios giving four, two, and one distinct locations were 2.5, 16, and 30, with zero migrations first at 30. In the Figure 8 reproduction, joint optimal had the lowest mean episode cost, and the coordinated heuristics both beat Always and Never. [Paper comparison](compare_paper.md)

**MMLF and Random are close.** We do not reproduce the paper’s MMLF-over-Random ordering. In the hard-cap E3 extension, 92 of 102 nominal paired intervals included zero. The two heuristics also track each other closely in the cap-one grid7 exact comparison. [Paired E3 comparisons](../results/v2/E3/paired_cost.csv)

**The heuristic gap grows with σ.** Relative to the exact joint optimum, the discounted cost gaps were 0.4%–1.2% at σ = 0.5 and 4.6%–14.5% at σ = 2. At σ = 2 and ρ in {2, 4} they were 6.8%–14.5%. Both heuristics remained well below MDP-single in all three σ = 2 settings. [Exact and simulated comparison](../results/capacity_audit/grid7_joint.csv)

**Hard-cap San Francisco result.** At 16 sites, eight players, ρ = 2, σ = 0.5, cap = 1 and 60 held-out slots, MMLF−MDP-single was -0.0095 [-0.0188, -0.0002] cost units per player per slot, about 0.4% of the MDP-single mean. MMLF−Random was +0.0036 [-0.0035, +0.0108], with no significant difference. Brackets show paired 95% intervals. [SF comparisons](../results/v2/E5/paired_differences.csv) · [Sigma sensitivity](../figures/fig_e5_sigma_sensitivity.pdf)

**What changed.** The earlier 2.4× coordination result was an artifact of the v1 soft-cap model with unnormalized sync, which permitted widespread co-location. [Archived v1](../results/v1/MODEL.txt)

**Low-ρ single-player behavior.** On 8,112 matched held-out sessions, γ = 0.99 narrowed the five positive average-cost gaps favoring Always. Discounted scoring at γ = 0.9 gave mixed results and reversed the ordering at 32 sites and ρ = 0.5 for the γ = 0.9 policy. Observed direction persistence was 58.0%, versus 32.7% under the fitted first-order model. Previous direction therefore provides predictive information beyond the current AP in this check. [Matched scoring](../results/E5_revision/low_rho_discounted_gaps.csv)

**Solver and scaling.** E4 timing slopes over the four largest N·M sizes per method were 1.08 for vectorization and 1.28 for the loop ablation. Native Spark measurements use a single-node, 8-physical-core Mac (4P+4E), with a fixed 6,316-run B1 workload. [Figure 6](../figures/fig6_solver_scaling.pdf)

**Single-node scaling.** B1 gained +0.79× speedup from four to eight workers using the displayed speedups. That is about 0.2 P-core-equivalents per added E-core under contention as a system-level estimate with unpinned workers. Spark at E=1 added 2.9% wall time versus serial (1682.00 versus 1633.81 s). We retained the anomalous E=8 rep-1 mean load of 80.5 under the CV rule (1.40%). In this case, the macOS load average overstates the degree of sustained contention indicated by the wall times. [Figure 9](../figures/fig9_mac_strong_scaling.pdf) · [Measured scaling table](../bench/mac_validated/speedup_table.md)

We prioritized validating the simulator over multi-node deployment: the capacity audit uncovered and fixed an allocation bug, and all heuristics were verified against the exact joint optimum. Scaling was measured on a single node (8 cores: 4 performance + 4 efficiency) with Spark standalone and 1–8 workers. The Amarel Slurm script is included but was not run.

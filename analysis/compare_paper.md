# EC+ paper comparison

[Zhang et al., EC+ (2017), §6.2](https://winlab.rutgers.edu/~wuyang/papers/sec.pdf)

The Fig. 6 and Fig. 8 paper reproductions use the no-cap configuration. Hard-cap runs are an extension.

| Claim | Paper value | Our value | Match? | Note |
|---|---|---|---|---|
| 6a. Low migration cost | 16 locations per lap | 16 locations at ρ=0 | Yes | Clockwise, γ=0.9. |
| 6b. Medium migration cost | 4 locations at approximately twice transmission cost | 8 at ρ=2. First 4 at ρ=2.5 | Partial | Clockwise, γ=0.9. |
| 6c. Higher migration cost | 2 locations | First 2 at ρ=16 | Yes | Clockwise, γ=0.9. |
| 6. Very high migration cost | 1 location and 0 migrations above roughly four times transmission cost | First 1 location and 0 migrations at ρ=30 | Partial | Clockwise, γ=0.9. Threshold is higher in this model. |
| 6d. Backward and stationary steps | 4 locations and migrations one slot later | Biased 6 locations, 5 moves (5, 11, 17, 19, 24). Clockwise 4 locations, 4 moves (4, 10, 16, 22) | Partial | ρ=2.5, γ=0.9, seed 0. First three moves lag one slot. |
| 8. Joint optimal placement | MDP-optimal performs best | Lowest mean episode cost 863.31 | Yes | Lower cost is better. |
| 8. MDP schemes versus Always and Never | Optimal, MMLF and Random beat both baselines | 863.31, 868.65, 869.39 vs 1052.50, 1530.24 | Yes | Mean episode cost. |
| 8. MMLF versus Random | MMLF is closer to optimal | MMLF minus Random -0.74 [-1.482, +0.002] | No | Paired 95% interval includes zero. |
| 8. Joint solve time | More than 60 s | 1.596 s, 177 iterations | No | E2 laptop measurement on different hardware and implementation. |

## E2 episode results (n = 50 paired seeds)

| Strategy | Mean cost [95% CI] | Mean migrations | Paired cost difference vs optimal [95% CI] |
|---|---:|---:|---:|
| MDP-optimal | 863.31 [837.21, 889.41] | 26.70 | +0.00 [+0.00, +0.00] |
| MDP-MMLF | 868.65 [843.41, 893.89] | 21.82 | +5.34 [+0.49, +10.19] |
| MDP-Random | 869.39 [844.10, 894.68] | 21.82 | +6.08 [+1.01, +11.15] |
| MDP-single | 893.05 [869.83, 916.27] | 32.98 | +29.74 [+23.08, +36.40] |
| Myopic | 952.75 [928.79, 976.71] | 11.36 | +89.44 [+76.98, +101.90] |
| Always | 1052.50 [1027.98, 1077.02] | 130.94 | +189.19 [+178.83, +199.55] |
| Never | 1530.24 [1441.80, 1618.68] | 0.00 | +666.93 [+582.34, +751.52] |

Positive paired differences favor MDP-optimal. Costs are in model cost units.

## Hard-cap extension and low-ρ follow-up

**MMLF and Random are close.** We do not reproduce the paper’s MMLF-over-Random ordering. In the hard-cap E3 extension, 92 of 102 nominal paired intervals included zero. The two heuristics also track each other closely in the cap-one grid7 exact comparison. [Paired E3 comparisons](../results/v2/E3/paired_cost.csv)

**The heuristic gap grows with σ.** Relative to the exact joint optimum, the discounted cost gaps were 0.4%–1.2% at σ = 0.5 and 4.6%–14.5% at σ = 2. At σ = 2 and ρ in {2, 4} they were 6.8%–14.5%. Both heuristics remained well below MDP-single in all three σ = 2 settings. [Exact and simulated comparison](../results/capacity_audit/grid7_joint.csv)

**Hard-cap San Francisco result.** At 16 sites, eight players, ρ = 2, σ = 0.5, cap = 1 and 60 held-out slots, MMLF−MDP-single was -0.0095 [-0.0188, -0.0002] cost units per player per slot, about 0.4% of the MDP-single mean. MMLF−Random was +0.0036 [-0.0035, +0.0108], with no significant difference. Brackets show paired 95% intervals. [SF comparisons](../results/v2/E5/paired_differences.csv) · [Sigma sensitivity](../figures/fig_e5_sigma_sensitivity.pdf)

**What changed.** The earlier 2.4× coordination result was an artifact of the v1 soft-cap model with unnormalized sync, which permitted widespread co-location. [Archived v1](../results/v1/MODEL.txt)

**Low-ρ single-player behavior.** On 8,112 matched held-out sessions, γ = 0.99 narrowed the five positive average-cost gaps favoring Always. Discounted scoring at γ = 0.9 gave mixed results and reversed the ordering at 32 sites and ρ = 0.5 for the γ = 0.9 policy. Observed direction persistence was 58.0%, versus 32.7% under the fitted first-order model. Previous direction therefore provides predictive information beyond the current AP in this check. [Matched scoring](../results/E5_revision/low_rho_discounted_gaps.csv)

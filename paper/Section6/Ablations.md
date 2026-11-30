# Ablations

Two controlled ablations use the same loss weights, early-stopping rule and five-seed ensemble
recipe as the baseline, changing only the inputs or the temporal context. Numbers below are on
the sealed holdout (65 shots); the FEC composite $S$ is included for reference only.

@import "../generated/model_ablations.md"

Table: Holdout physical metrics and $S$ for the baseline and two ablations. Baseline: centred window-9 smoother with core Thomson. *Actuators + $I_p$ only*: Thomson columns zeroed. *Causal*: trailing window-9 average and backward difference (past frames only).

**Actuators + $I_p$ vs.\ core Thomson.** Zeroing the Thomson channels leaves the LCFS almost
unchanged (mean Hausdorff 46.1 mm against 45.5 mm) and $R^2_{q_{95}}$ essentially identical
(0.9139 vs 0.9133). The kinetic profiles matter for pressure and current peaking: $R^2_{\beta_N}$
falls from 0.6779 to 0.6456, while $R^2_{\ell_i}$ is essentially flat (0.6847 vs 0.6742). The
O-point offset grows from 11.7 mm to 14.8 mm; the X-point is slightly closer (30.3 mm vs 34.3 mm).
Coil currents and $I_p$ already carry most of the boundary geometry; Thomson mainly tightens
$\beta_N$ and the magnetic axis.

**Causal context vs.\ window-9 smoother.** Replacing the centred average and central difference
with a trailing average and backward difference of the same window length (past and present frames
only) costs about 5 mm of mean LCFS Hausdorff (50.9 mm vs 45.5 mm), 4 mm of X-point offset
(38.7 mm vs 34.3 mm) and drops $R^2_{\ell_i}$ from 0.6742 to 0.6326. $R^2_{\beta_N}$ and
$R^2_{q_{95}}$ stay within 0.01 of the baseline. Future context therefore helps the boundary tips
and $\ell_i$ more than the scalar heads; a causal variant remains within a few millimetres of the
offline smoother on the holdout.

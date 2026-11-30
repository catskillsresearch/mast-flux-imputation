| model | holdout Hausdorff (mm) | holdout O-pt (mm) | holdout X-pt (mm) | holdout $R^2_{q_{95}}$ | holdout $R^2_{\beta_N}$ | holdout $R^2_{\ell_i}$ | holdout $S$ |
|---|---|---|---|---|---|---|---|
| baseline (window-9 smoother + Thomson) | 45.5 | 11.7 | 34.3 | 0.9133 | 0.6779 | 0.6742 | 0.934444 |
| actuators + $I_p$ only (no Thomson) | 46.1 | 14.8 | 30.3 | 0.9139 | 0.6456 | 0.6847 | 0.927615 |
| causal window-9 context (past frames only) | 50.9 | 12.7 | 38.7 | 0.9083 | 0.6743 | 0.6326 | 0.930518 |

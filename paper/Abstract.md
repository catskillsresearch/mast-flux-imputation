# Abstract

We describe a model that imputes the MAST poloidal flux map $\psi(R,Z)$ on a $65\times65$ grid,
together with $q_{95}$ and $\beta_N$, at every EFIT++ time from measurements that exclude magnetic
probes and flux loops: the poloidal-field and toroidal-field coil currents, the plasma current and
the core Thomson-scattering profiles. The model is trained only on open data from the UK FAIR-MAST
archive, with the EFIT++ reconstructions stored there as ground truth. It is an ensemble of five
residual networks that output the coefficients of a 60-mode principal-component basis of EFIT++
flux, with linear scalar heads for $q_{95}$ and $\beta_N$. Calibration combines a coefficient loss
with per-shot curve distances between the predicted and EFIT++ traces of $q_{95}$, $\beta_N$,
elongation, triangularity, plasma volume and magnetic-axis position; the shape traces are read from
the predicted flux by differentiable extractors, and checkpoints are selected on archive validation
shots only. On a sealed holdout of 65 archive shots (3,449 frames), without magnetic probes, the
last closed flux surface lies within a mean Hausdorff distance of 45.5 mm of EFIT++, the O-point
within 11.7 mm and the X-point within 34.3 mm, and $q_{95}$ follows EFIT++ within 3–6% of its
per-shot range. Ablations isolate the contribution of core Thomson scattering and of non-causal
temporal context. The FEC composite score $S$ is reported as a secondary comparison with the
challenge metric ($S=0.934444$ on the holdout; $S=0.899573$ on three held-out validation shots).
The largest remaining errors are $\beta_N$ in the last frames of each shot, the plasma boundary
near its top and bottom, and the shape scalars of the validation shots.

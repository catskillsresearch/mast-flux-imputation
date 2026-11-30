# Target and route

The quantities a user of an imputed equilibrium asks for are physical: where the last closed flux
surface (LCFS), O-point and X-points sit; how $q_{95}$, $\beta_N$, elongation, triangularity,
volume, the magnetic axis and $\ell_i$ evolve over the shot. Call this the **route**. It is what
a physicist checks for each shot in the viewer of the repository (`app/fec_site`). The model is
calibrated on the route directly: its loss contains the per-shot curve distance between the
predicted and the EFIT++ trace of each scalar, and its checkpoints are chosen by the same
distances on archive validation shots. Results lead with these physical metrics.

The FEC MAST composite $S$ pools $R^2$ of $\psi$, $q_{95}$ and $\beta_N$ with a boundary distance
and seven shape-consistency terms (Metric section). Call this the **target**. $R^2_\psi$ carries
55% of the weight and is pooled over pixels, so it is dominated by the large-scale vacuum field
that the coil currents largely determine; it says little about where the plasma boundary is. We
report $S$ for comparison with the challenge scoring code, but treat it as secondary to the route.

That same-machine framing is the physically well-posed version of the FEC question: once a
device has its own PF coil set and discharge archive, supervised imputation on that archive is the
natural baseline, and cross-machine transfer or label-free fits measure something harder and
different [@fec2026results].

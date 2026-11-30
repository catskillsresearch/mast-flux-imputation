# Related work

Free-boundary equilibrium reconstruction from magnetic measurements goes back to [@lao1985];
textbook treatments of tokamak equilibria are given by [@freidberg2014; @wesson2011]. Reduced-order
representations of fields by principal component analysis / proper orthogonal decomposition
[@pearson1901; @hotelling1933; @berkooz1993] underlie the output space of the model.

Neural surrogates of EFIT have been developed for several machines, almost always with magnetic
probes and flux loops as the primary inputs. On KSTAR, a deep network constrained by measured
magnetics reconstructs the Grad–Shafranov flux and toroidal current density to offline-EFIT quality
[@joung2019]. On EAST, a compact network maps 84 magnetic signals (probes, flux loops, PF coil
currents and $I_p$) to a $129\times129$ poloidal-flux grid fast enough for real-time use
[@lu2023]. The EFIT-AI programme builds model-order-reduction surrogates for DIII-D across
magnetics-only, MSE-constrained and kinetic reconstructions [@lao2022efitai; @madireddy2024],
including the probabilistic, Grad–Shafranov-constrained EFIT-Prime ensemble. These works speed up
or regularise a magnetics-based reconstruction; they do not ask how much equilibrium geometry
survives when the magnetic sensors are removed.

Non-magnetic observers of equilibrium geometry are rarer. Soft X-ray and extreme-ultraviolet (EUV)
tomography can locate the plasma and support optical feedback without pickup coils
[@chandra2023]; soft X-ray inversions have long been used as shape-sensitive diagnostics. The
present work sits between these lines: like the neural EFIT surrogates it learns a map from
archive EFIT++ labels, but like the non-magnetic observers it deliberately withholds probes and
flux loops, keeping only actuators, $I_p$ and core Thomson profiles on a single machine (MAST)
where the PF coil set and discharge archive are known.

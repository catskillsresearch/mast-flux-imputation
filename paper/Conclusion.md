# Conclusion

From coil currents, plasma current and core Thomson scattering alone, with no magnetic sensors,
the model imputes the MAST flux map so that on a sealed holdout of 65 FAIR-MAST shots the LCFS
lies within 45.5 mm (mean Hausdorff) of EFIT++, the O-point within 11.7 mm and the X-point within
34.3 mm, with $q_{95}$ within 3–6% of its per-shot range. It is a 60-mode principal-component
basis of EFIT++ flux driven by an ensemble of five residual networks with scalar heads for
$q_{95}$ and $\beta_N$, calibrated on per-shot curve distances of the scalar time series read
through differentiable extractors, and selected on archive validation shots. Ablations separate
the contribution of core Thomson profiles from actuators and $I_p$, and of non-causal temporal
context from a past-only smoother. Training, selection and evaluation use only open FAIR-MAST
data; the scoring code and output template are those of the FEC MAST task, whose composite $S$
($0.934444$ on the holdout) is reported secondarily. The remaining errors are $\beta_N$ at the
end of each shot, the top and bottom of the plasma boundary and the X-point position, and the
shape scalars of the validation shots. The repository, the paper sources and all result tables
are reproducible from public data.

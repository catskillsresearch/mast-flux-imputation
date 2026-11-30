# Boundary and critical points

On the sealed holdout of 65 shots (3,449 frames), without magnetic probes, the LCFS of the model
lies within a mean Hausdorff distance of **45.5 mm** of EFIT++, the O-point within **11.7 mm** and
the X-point within **34.3 mm**. The viewer flags, per frame, the boundary and critical-point
distances between the predicted and the EFIT++ map. Their fold means are:

@import "../generated/model_route.md"

Table: Boundary and critical-point distances. Tip gap: vertical gap of the LCFS top or bottom of at least 50 mm; flips: frames where the predicted map is limited and EFIT++ diverted, or the reverse.

The 95th-percentile Hausdorff distance on the holdout is 102.3 mm. The largest boundary errors are
at the top and bottom of the LCFS: 32.4% of holdout frames have a tip gap of at least 50 mm, and
3.6% of frames flip between limited and diverted. The three validation shots have smaller
distances on every row (mean Hausdorff 37.1 mm, O-point 7.3 mm, X-point 14.1 mm).

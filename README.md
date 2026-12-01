# GRMHDSnapshots.jl

Load snapshots from GRMHD simulations – for now, supports KORAL-style, iharm3d/KHARMA (FMKS) and H-AMR snapshots, more can be added as needed. Used in [PlasmaScope.jl](https://github.com/aplavin/PlasmaScope.jl) for dataset access.

Supports the native dump formats and, for KORAL, the equivalent zarr representation. H-AMR dumps load as their own AMR blocks; `resample` turns them into a uniform grid.
See `load_snapshot()` (which auto-detects the format) for details.

Several snapshots of one run on the same grid make a `GRMHDSequence(snapshots)`: their fluid stacked along a time axis, sampled at a point and time with `sample(seq, x, y, z, t, Nearest())` (the snapshot nearest in time).

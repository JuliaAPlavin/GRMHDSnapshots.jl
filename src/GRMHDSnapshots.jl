module GRMHDSnapshots

using HDF5
using StaticArrays
using LinearAlgebra: Diagonal, cross
using IntervalSets
using Unitful, UnitfulAstro
using NamedDims: NamedDimsArray
using DataManipulation: filtermap, flatmap, mapview
using OhMyThreads: tforeach, tmap, @tasks, chunks
import StructArrays
import ForwardDiff
import Adapt
import Mmap
using Zarr: zopen, ZGroup
using ZarrZfp

export GRMHDSnapshot, GRMHDSequence, Nearest, snapshot, TensorGrid, BlockGrid, load_snapshot, resample, load_koral, load_iharm, load_hamr, load_grid, r_min, r_max,
    plasma_state, map_plasma, fluid_ucon, fluid_velocity, flow_speed, proper_velocity, lapse, grav_redshift, volume_ratio, ks_to_bl, lunit, rhounit, bunit, eddington_mass_unit,
    comoving_bsq, comoving_B_gauss, bfield_magnitude, magnetization, plasma_beta
public grid_sample, native_coord

include("coordinates.jl")

"""
    TensorGrid(r_prof, th_grid, φ0, dφ)

Tensor-product spherical grid: cell `(φ=k, θ=j, r=i)` is centred at `r_prof[i]`, `th_grid[i, j]`, `φ0 + (k - 1)·dφ`.
"""
struct TensorGrid{Rp, Re, Tg, T}
    r_prof::Rp      # radial cell centres
    r_extent::Re    # r_prof[1]..r_prof[end], stored: readable without indexing r_prof, which may live on a GPU
    th_grid::Tg     # θ cell centres, (r, θ)
    φ0::T
    dφ::T
end

TensorGrid(r_prof, th_grid, φ0, dφ) = TensorGrid(r_prof, first(r_prof)..last(r_prof), th_grid, φ0, dφ)

# By value: the default compares the arrays by identity. `r_extent` follows from `r_prof`.
Base.:(==)(a::TensorGrid, b::TensorGrid) = a.r_prof == b.r_prof && a.th_grid == b.th_grid && a.φ0 == b.φ0 && a.dφ == b.dφ
Base.hash(g::TensorGrid, h::UInt) = hash((g.r_prof, g.th_grid, g.φ0, g.dφ), hash(TensorGrid, h))

"""
    BlockGrid(coords, level, coord, nb, startx, ext0, r_extent)

Block-structured AMR grid of `nb` level-0 blocks per direction (r, θ, φ) in the native coordinates `coords`, every block
with the same cell counts `bs`, those of the fluid array `(φ, θ, r, block)`. Block `b` at level `l = level[b]` covers
native `startx + coord[b]·ext0/2^l` to `startx + (coord[b] + 1)·ext0/2^l`; its 0-based cell `i` is centred at
`startx + (coord[b]·bs + i + 1/2)·ext0/(bs·2^l)`. `sample` takes the nearest cell.
"""
struct BlockGrid{C, Tb, L, P, S, Re}
    coords::C                 # native → Kerr-Schild map: HAMRSph() or a HAMRCyl
    table::Tb                 # Int32 (r, θ, φ) block lattice at level `lmax`: the block owning each slot, 0 = none
    lmax::SVector{3,Int32}
    level::L                  # per block: refinement level per direction (r, θ, φ), SVector{3,Int32}
    coord::P                  # per block: its position per direction, in units of its own size
    startx::S                 # native coordinates of the grid's lower corner, SVector{3}
    ext0::S                   # native extent of a level-0 block, SVector{3}
    r_extent::Re              # radial interval with data; all blocks overlapping it are present
end

BlockGrid(coords, level, coord, nb, startx, ext0, r_extent) =
    BlockGrid(coords, _block_table(level, coord, nb), _lmax(level), level, coord, startx, ext0, r_extent)

# The finest level per direction.
_lmax(level) = SVector{3,Int32}(ntuple(d -> maximum(l -> l[d], level), 3))

# The block lattice at level `_lmax(level)` of `nb` level-0 blocks per direction, each block's slots painted with its index.
function _block_table(level, coord, nb)
    L = _lmax(level)
    table = zeros(Int32, Tuple(nb .* 2 .^ L))
    foreach(b -> table[ntuple(d -> _relevel(coord[b][d]:coord[b][d], L[d] - level[b][d]) .+ 1, 3)...] .= b, eachindex(level))
    table
end

# Native centre of the 0-based cell `i` at level `l` in one direction: level-0 blocks of extent `e` and `n` cells from `x0`.
_cell_center(x0, e, n, l, i) = x0 + (2i + 1)*(e/(2(n << l)))

# Native cell centres per direction (r, θ, φ) of a block at level `l` and position `c`, of `bs` cells per direction.
_block_centers(startx, ext0, l, c, bs) =
    map((x0, e, l, c, n) -> map(i -> _cell_center(x0, e, n, l, c*n + i), 0:n-1), Tuple(startx), Tuple(ext0), Tuple(l), Tuple(c), bs)

# The 0-based cells, at its own level, of a block at position `c` with `n` cells, in one direction.
_cells(c, n) = c*n .+ (0:n-1)

# 0-based cells at level L+s covering the 0-based cells `rng` at level L (dyadic grids aligned at startx).
_relevel(rng::AbstractUnitRange, s::Integer) = s ≥ 0 ? ((first(rng) << s):((last(rng) + 1) << s) - 1) : ((first(rng) >> -s):(last(rng) >> -s))

# a mass in M☉, of any real number type
const SolarMass = Quantity{<:Real, dimension(u"Msun"), typeof(u"Msun")}

# `M_unit` (code mass unit) and `MBH` (black-hole mass) are masses in M☉ (`SolarMass`; M☉ keeps them in Float32 range,
# grams would not), each with its own type parameter (`Um`, `Ub`): `nothing` when unknown — scale-free dumps (e.g.
# iharm3d/KHARMA, H-AMR, non-radiative koral) store neither, and each can be supplied independently.
# The unit scalars needing an unknown one (`lunit`: MBH; `rhounit`/`bunit`: both) throw rather than compute with `nothing`.
# `fluid` is an array of per-cell records, `(:φ,:θ,:r)` for a `TensorGrid`, `(:φ,:θ,:r,:block)` for a `BlockGrid`, with
# the keys `ρ` (density), `ug` (internal energy density, code units as ρ), `ũ` (relative 4-velocity ũ^i) and `B` (lab
# field B^i), vectors in Kerr-Schild components of the grid's spherical coordinates; a partial load holds only the
# requested keys, in that order. One interleaved record per cell: an interpolation reads each stencil corner from one place.
# `grid` (a `TensorGrid` or a `BlockGrid`) places the cells of `fluid`.
# `R` turns grid Cartesian coordinates into the spin frame (black-hole spin along +z): the spin-frame point p is the grid
# point Rᵀp. It is a `Val` of an integer `SMatrix`, so every kernel gets its entries as compile-time constants.
# `sample` and the grid maps return vectors in spin-frame Kerr-Schild components.
struct GRMHDSnapshot{F, G, T, Rt, Um<:Union{Nothing,SolarMass}, Ub<:Union{Nothing,SolarMass}}
    fluid::F
    grid::G
    R::Rt
    spin::T
    gam::T
    t::T
    M_unit::Um
    MBH::Ub
end

"""
    GRMHDSequence(snapshots)

Snapshots of one simulation run as one dataset, the time-resolved [`GRMHDSnapshot`](@ref): `fluid` holds their records
along a last axis, `(:φ, :θ, :r, :t)`, and `t` their times, strictly increasing, so `fluid[t = i]` is the fluid at time
`t[i]`. `grid` (a [`TensorGrid`](@ref)), `R`, `spin`, `gam`, `M_unit` and `MBH` are those of every snapshot.
[`sample`](@ref) and [`snapshot`](@ref) take a rule in time, such as [`Nearest`](@ref).

`snapshots` may be a lazy vector, such as `mapview(load, idxs)`: then only the first snapshot and the one being copied are
in memory beside the sequence.

Throws an `ArgumentError` unless the snapshots are on equal `TensorGrid`s, agree in `R`, `spin`, `gam`, `M_unit`, `MBH`
and the fluid record type, and have strictly increasing times.
"""
struct GRMHDSequence{F, G<:TensorGrid, T, Ts, Rt, Um<:Union{Nothing,SolarMass}, Ub<:Union{Nothing,SolarMass}}
    fluid::F
    grid::G
    R::Rt
    spin::T
    gam::T
    t::Ts
    M_unit::Um
    MBH::Ub
end

function GRMHDSequence(snaps::AbstractVector)
    s1 = first(snaps)
    fluid = similar(parent(s1.fluid), size(s1.fluid)..., length(snaps))
    t = map(eachindex(snaps), axes(fluid, 4)) do j, i
        s = j == firstindex(snaps) ? s1 : snaps[j]     # each snapshot read once
        s.grid isa TensorGrid || throw(ArgumentError("a GRMHDSequence takes snapshots on a TensorGrid only"))
        foreach((:grid, :R, :spin, :gam, :M_unit, :MBH)) do k
            isequal(getproperty(s, k), getproperty(s1, k)) || throw(ArgumentError("the snapshots of a GRMHDSequence differ in `$k`"))
        end
        eltype(s.fluid) == eltype(s1.fluid) || throw(ArgumentError("the snapshots of a GRMHDSequence differ in the fluid record type"))
        copyto!(view(fluid, :, :, :, i), parent(s.fluid))
        s.t
    end
    issorted(t; lt = ≤) || throw(ArgumentError("the snapshot times $t are not strictly increasing"))
    GRMHDSequence(NamedDimsArray(fluid, (:φ, :θ, :r, :t)), s1.grid, s1.R, s1.spin, s1.gam, t, s1.M_unit, s1.MBH)
end

# A snapshot or a sequence: they have the same units and radial extent.
const _SnapshotOrSequence = Union{GRMHDSnapshot, GRMHDSequence}

"""
    Nearest()

The rule in time of [`sample`](@ref) and [`snapshot`](@ref) on a [`GRMHDSequence`](@ref): the snapshot nearest in time, the earlier of two
equally near.
"""
struct Nearest end

"""
    load_snapshot(path; kwargs...)

Load a single GRMHD snapshot, auto-detecting the on-disk format:
- `.h5` with a `prims` dataset → iharm3d/KHARMA FMKS ([`load_iharm`](@ref));
- `.h5` with a `quants/` group → koral ([`load_koral`](@ref));
- a `.../RUN.zarr/snapNNNN` path → koral Zarr ([`load_koral`](@ref));
- a directory with `parameters` and `new_dump0` → H-AMR, either `parameters` layout ([`load_hamr`](@ref); needs its `rcyl` and `spin_axis` kwargs):
  the dump's native blocks on a [`BlockGrid`](@ref), which [`resample`](@ref) turns into the uniform grid.

`kwargs...` go to the selected loader. Every loader accepts `fields` (a nonempty subset of `(:ρ, :ug, :ũ, :B)`, default
`(:ρ, :ũ, :B)`) and `M_unit`/`MBH`; use the explicit loaders for their format-specific options.
"""
function load_snapshot(path::AbstractString; kwargs...)
    p = rstrip(path, '/')
    fmt = snapshot_format(p)
    fmt === :iharm && return load_iharm(p; kwargs...)
    fmt === :hamr && return load_hamr(p; kwargs...)
    load_koral(p; kwargs...)
end

"""
    snapshot_format(path) -> Symbol

Detect a snapshot's on-disk format: `:iharm` for an iharm3d/KHARMA `.h5` dump (a `prims` dataset),
`:hamr` for an H-AMR dump directory (`parameters`, `new_dump0`), or `:koral` for the koral
layout (a `.h5` with a `quants/` group, or a Zarr snapshot path).
"""
function snapshot_format(path::AbstractString)
    p = rstrip(path, '/')
    all(f -> isfile(joinpath(p, f)), ("parameters", "new_dump0")) && return :hamr
    endswith(p, ".h5") || return :koral        # Zarr snapshot/run path
    h5open(p, "r") do h5
        haskey(h5, "quants") ? :koral :
        haskey(h5, "prims")  ? :iharm :
        throw(ArgumentError("unrecognized HDF5 snapshot format (no `quants/` or `prims`): $p"))
    end
end

"""
    load_koral(path; kwargs...)

Load a raw `.h5` snapshot or a Zarr snapshot path.

# Arguments
- `path`: `.h5` file, or `.../RUN.zarr/snapNNNN` store snapshot path.
- `kwargs...`: Forwarded to the selected loader; both take `fields = (:ρ, :ũ, :B)` (the fluid fields to read, a
  nonempty subset of `(:ρ, :ug, :ũ, :B)`) and `M_unit = nothing, MBH = nothing` (masses, e.g. `6.5e9u"Msun"`), each overriding the header's value
  independently. Without them the header units are used for radiative runs only, as described for the store method
  `load_koral(store, snapname)`.

# Returns
- `GRMHDSnapshot` whose `fluid` records hold the requested fields, in the order `(ρ, ug, ũ, B)`; `Float64` for `.h5`,
  `Float32` for Zarr.
"""
function load_koral(path::AbstractString; kwargs...)
    p = rstrip(path, '/')
    endswith(p, ".h5") ?
        load_koral_h5(p; kwargs...) :
        load_koral(zopen(dirname(p), "r")::ZGroup, basename(p); kwargs...)
end

# Units (M_unit, MBH) of a koral snapshot: each keyword if given, else from the header if the run is radiative, else
# `nothing`. The header's `M_unit` is KORAL's rhoGU2CGS(1), a density in g/cm³, turned into a mass (≈ M_bh: KORAL's
# mass unit) with r_g from the header's `M_bh` [M☉]; it and `M_bh` are real only for radiative runs (as in ipole):
# otherwise the run is scale-free and they are placeholders. `hdr()` gives the header's `(; M_unit, M_bh)`, read only when used.
function _koral_units(radiative::Bool, hdr; M_unit, MBH)
    h = radiative ? hdr() : nothing
    Mbh_hdr = radiative ? h.M_bh*u"Msun" : nothing
    (M_unit = !isnothing(M_unit) ? _in_msun(M_unit) : radiative ? _in_msun(h.M_unit*u"g/cm^3"*_rg(Mbh_hdr)^3) : nothing,
     MBH = !isnothing(MBH) ? _in_msun(MBH) : Mbh_hdr)
end

function load_koral_h5(path::AbstractString; fields = (:ρ, :ũ, :B), M_unit = nothing, MBH = nothing)
    ks = _fluid_keys(fields)
    h5open(path, "r") do h5
        rd(name) = read(h5["quants/$name"])
        fluid = _interleave(map(names -> _koral_column(Float64, map(rd, names)), _KORAL_COMPONENTS[ks]))

        # grid datasets are (φ, θ, r); read only the parts used: r along r, θ over (θ, r), φ along φ
        n3 = size(h5["grid_out/r"], 1)
        r_prof  = Float64.(h5["grid_out/r"][1, 1, :])
        th_grid = Float64.(permutedims(h5["grid_out/th"][1, :, :]))
        ph = h5["grid_out/ph"][:, 1, 1]
        φ0_file = Float64(ph[1]); dφ = (Float64(ph[n3]) - φ0_file)/(n3 - 1)
        # ipole convention: file φ + π.
        φ0 = φ0_file + π

        rdscalar(name) = Float64(read(h5[name]))
        radiative = haskey(h5, "header/has_radiation") && read(h5["header/has_radiation"]) != 0
        u = _koral_units(radiative, () -> (M_unit = rdscalar("header/units/M_unit"), M_bh = rdscalar("header/units/M_bh"));
                         M_unit, MBH)
        GRMHDSnapshot(fluid, TensorGrid(r_prof, th_grid, φ0, dφ), Val(one(SMatrix{3,3,Int})),
            rdscalar("header/bhspin"), rdscalar("header/gam"), rdscalar("t"), u.M_unit, u.MBH)
    end
end

const _FLUID_KEYS = (:ρ, :ug, :ũ, :B)

# The requested fluid fields in the canonical record order.
function _fluid_keys(fields)
    fields ⊆ _FLUID_KEYS || throw(ArgumentError("unknown fluid field(s) in $fields"))
    isempty(fields) && throw(ArgumentError("no fluid fields requested"))
    filter(in(fields), _FLUID_KEYS)
end

# koral datasets of each fluid field
const _KORAL_COMPONENTS = (ρ = ("rho",), ug = ("uint",), ũ = ("U1", "U2", "U3"), B = ("B1", "B2", "B3"))

_koral_column(::Type, (a,)::Tuple{AbstractArray}) = a
_koral_column(::Type{T}, cs::NTuple{3,AbstractArray}) where {T} = StructArrays.StructArray{SVector{3,T}}(cs)

# Field arrays → one dense `(:φ,:θ,:r)` array of records, in a single pass; the StructArray is only a zero-copy view.
_interleave(cols::NamedTuple) = NamedDimsArray(Array(StructArrays.StructArray(cols)), (:φ, :θ, :r))

"""
    load_grid(store)

Load shared grid arrays from a Zarr run store.

# Arguments
- `store`: Open Zarr run store containing `r`, `th`, and `ph`.

# Returns
- [`TensorGrid`](@ref).
"""
function load_grid(store::ZGroup)
    rd(name) = store[name][:, :, :]
    r = rd("r"); th = rd("th"); ph = rd("ph")
    n1 = size(r, 3); n2 = size(r, 2); n3 = size(r, 1)
    φ0_file = Float64(ph[1, 1, 1])
    TensorGrid(Float64[r[1, 1, i] for i in 1:n1],
               Float64[th[1, j, i] for i in 1:n1, j in 1:n2],
               φ0_file + π,
               (Float64(ph[n3, 1, 1]) - φ0_file)/(n3 - 1))
end

"""
    load_koral(store, snapname; fields=(:ρ, :ũ, :B), grid=load_grid(store), M_unit=nothing, MBH=nothing)

Load one snapshot from an open Zarr run store.

# Arguments
- `store`: Open Zarr run store.
- `snapname`: Snapshot group name, e.g. `"snap002000"`.
- `fields`: Fluid fields to read; a nonempty subset of `(:ρ, :ug, :ũ, :B)`.
- `grid`: Cached grid from `load_grid(store)`.
- `M_unit`, `MBH`: physical units (masses, e.g. `6.5e9u"Msun"`; stored in M☉), each overriding the header independently. Otherwise both come from the
  header if the run is radiative (`has_radiation` present and nonzero), else are `nothing`: as in ipole, the header
  units are real only for radiative runs, a scale-free run stores placeholders. The header's `M_unit` is a density
  (g/cm³), converted to a mass with r_g from its `M_bh`, so `rhounit` is that density.

# Returns
- `GRMHDSnapshot` whose `fluid` records hold the requested fields, in the order `(ρ, ug, ũ, B)`; `Float32`.
"""
function load_koral(store::ZGroup, snapname::AbstractString;
                    fields = (:ρ, :ũ, :B), grid = load_grid(store), M_unit = nothing, MBH = nothing)
    ks = _fluid_keys(fields)
    snap = store[snapname]::ZGroup
    rd(name) = Threads.@spawn snap[name][:, :, :]                # each zfp chunk decompresses independently
    # launch every requested component up front so the reads decompress concurrently, then interleave
    tasks = NamedTuple{ks}(map(k -> map(rd, _KORAL_COMPONENTS[k]), ks))
    fluid = _interleave(map(ts -> _koral_column(Float32, map(fetch, ts)), tasks))

    sc(x) = Float64(x)
    hdr = store.attrs
    u = _koral_units(get(hdr, "has_radiation", 0) != 0, () -> (M_unit = sc(hdr["units"]["M_unit"]), M_bh = sc(hdr["units"]["M_bh"]));
                     M_unit, MBH)
    GRMHDSnapshot(fluid, grid, Val(one(SMatrix{3,3,Int})), sc(hdr["bhspin"]), sc(hdr["gam"]), sc(snap.attrs["t"]), u.M_unit, u.MBH)
end

"""
    load_iharm(path; fields=(:ρ, :ũ, :B), M_unit=nothing, MBH=nothing)

Load an iharm3d/KHARMA `.h5` dump in FMKS coordinates (`header/metric` == `"FMKS"`/`"MMKS"`).

The packed `prims` array holds the primitives in *native* FMKS components; the relative velocity
`ũ^i` and lab field `B^i` are transformed to Kerr-Schild `(r, θ, φ)` components at load via the
spatial Jacobian `J₃(r, θ)` (matching ipole's reconstruction), so the result is an ordinary
[`GRMHDSnapshot`] that all downstream physics/interpolation handles unchanged.

# Arguments
- `fields`: fluid fields to read; a nonempty subset of `(:ρ, :ug, :ũ, :B)`. The `fluid` records hold these, in the order `(ρ, ug, ũ, B)`.
- `M_unit`, `MBH`: physical units (code mass unit, black-hole mass), masses (e.g. `6.5e9u"Msun"`; stored in M☉), each optional (default `nothing`). These
  dumps are scale-free (no units stored): `MBH` enables `lunit`, both together `rhounit`/`bunit`; those missing a unit throw.

# Returns
- `GRMHDSnapshot`.
"""
function load_iharm(path::AbstractString; fields = (:ρ, :ũ, :B), M_unit = nothing, MBH = nothing)
    ks = _fluid_keys(fields)
    h5open(path, "r") do h5
        rd(name) = read(h5[name])
        metric = strip(c -> c == '\0' || c == ' ', rd("header/metric"))
        metric in ("FMKS", "MMKS") ||
            throw(ArgumentError("only FMKS iharm/KHARMA dumps are supported, got metric = $(repr(metric))"))
        n1 = Int(rd("header/n1")); n2 = Int(rd("header/n2")); n3 = Int(rd("header/n3"))
        # grid start/step under header/geom/; FMKS shape params under header/geom/mmks/ (ipole's dir for FMKS).
        geom(name) = rd("header/geom/$name"); fmks(name) = rd("header/geom/mmks/$name")
        sx1, sx2, sx3 = geom("startx1"), geom("startx2"), geom("startx3")
        dx1, dx2, dx3 = geom("dx1"), geom("dx2"), geom("dx3")
        coords = FMKS(startx1 = sx1, hslope = fmks("hslope"), mks_smooth = fmks("mks_smooth"),
                      poly_xt = fmks("poly_xt"), poly_alpha = fmks("poly_alpha"))

        # zone-centered native coords (Julia index i → 0-based i-1). r depends on X1 only, θ on (X1, X2).
        X1(i) = sx1 + (i - 0.5)*dx1
        X2(j) = sx2 + (j - 0.5)*dx2
        r_prof  = Float64[first(bl_coord(coords, X1(i), X2(1))) for i in 1:n1]
        th_grid = Float64[last(bl_coord(coords, X1(i), X2(j)))  for i in 1:n1, j in 1:n2]

        # prims: HDF5 (n1,n2,n3,n_prim) row-major → Julia (n_prim,n3,n2,n1). Slots: 1=RHO, 2=UU, 3-5=U1-3, 6-8=B1-3.
        prims = rd("prims")
        # native contravariant 3-vector → KS: v_KS = J₃·v_nat, J₃(r,θ) built once per (i,j) and reused over φ.
        J = [jacobian_spatial(coords, X1(i), X2(j)) for i in 1:n1, j in 1:n2]
        tovec(s, k, j, i) = J[i, j] * SVector(prims[s, k, j, i], prims[s + 1, k, j, i], prims[s + 2, k, j, i])
        cellf = (ρ = (k, j, i) -> prims[1, k, j, i], ug = (k, j, i) -> prims[2, k, j, i], ũ = (k, j, i) -> tovec(3, k, j, i), B = (k, j, i) -> tovec(6, k, j, i))
        fluid = NamedDimsArray(_cellmap(cellf[ks], (n3, n2, n1)), (:φ, :θ, :r))

        sc(x) = Float64(x)   # heterogeneous header scalars → uniform Float64 struct fields
        # φ = X3 (zone-centered); no +π offset (that is specific to the koral converter).
        GRMHDSnapshot(fluid, TensorGrid(r_prof, th_grid, sc(sx3 + 0.5*dx3), sc(dx3)), Val(one(SMatrix{3,3,Int})), sc(fmks("a")), sc(rd("header/gam")), sc(rd("t")), _in_msun(M_unit), _in_msun(MBH))
    end
end

# The records `(; key = fs[key](k, j, i), …)` of every cell (k, j, i) of a grid of size `n`.
_cellmap(fs::NamedTuple, n) = [map(f -> f(k, j, i), fs) for k in 1:n[1], j in 1:n[2], i in 1:n[3]]

"""
    load_hamr(dir; rcyl, spin_axis, rmin=nothing, rmax=nothing, fields=(:ρ, :ũ, :B), lazy=false, M_unit=nothing, MBH=nothing)

Load an H-AMR native dump directory (`parameters`, `new_dump0`, `new_dump1`, …) as its own AMR blocks, without
resampling: a [`GRMHDSnapshot`](@ref) on a [`BlockGrid`](@ref), `fluid` indexed `(:φ, :θ, :r, :block)`. `sample`
returns the nearest stored cell's record; [`resample`](@ref) turns it into a uniform [`TensorGrid`](@ref) snapshot.

Radial selection is by whole blocks: those whose radial extent overlaps `[rmin, rmax]` are kept, and `r_extent` of
the grid is `[rmin, rmax]` clipped to the grid's radial range.

Both `parameters` layouts are supported, told apart by the file size: the old one (refinement in φ only, block
metadata in `dir/grid`) and the new one (refinement in each direction, block metadata in the run's
`gdumps/grid`, `grid1`, … next to `dir`, i.e. `joinpath(dirname(dir), "gdumps", "grid")`).

The dump stores the 4-velocity `u^μ` and lab field `B^i` in native components; each stored cell is transformed to
Kerr-Schild components at its own center via the analytic spatial Jacobian, and `u^μ` is converted to the relative
velocity `ũ^i` with the Kerr-Schild metric of the spin frame at the cell center's spin-frame colatitude. Stored values
are placed at the standard cell centers of their block (see [`BlockGrid`](@ref)). The `fluid` records are `Float32`
(the dump precision); transforms are computed in `Float64`.

# Arguments
- `rcyl`: the run's θ coordinates, required since they are not stored in the dump files. A number is the
  cylindrification radius ([`HAMRCyl`](@ref); HARMPI `global_x10 = log(rcyl)`; 24.32 for the EHT code-comparison
  run), assuming cylindrified Gammie θ with hslope = 1 and HARMPI's default corner `x20 = -1 + 1/n2` (`n2` the
  θ cell count); old layout only. Such a grid loads, and the grid maps work on it, but point lookup (`sample`) does
  not. `nothing` is plain θ = π/2·(1 + X2) ([`HAMRSph`](@ref)).
- `spin_axis`: the black-hole spin direction in grid Cartesian coordinates, required since the dumps do not store it: one
  of `(1, 0, 0)`, `(-1, 0, 0)`, `(0, 1, 0)`, `(0, -1, 0)`, `(0, 0, 1)`; e.g. `(0, 0, 1)` for the EHT code-comparison
  run.
- `rmin`, `rmax`: radial range; `nothing` extends to the grid edge.
- `fields`: fluid fields to read; a nonempty subset of `(:ρ, :ug, :ũ, :B)`. The `fluid` records hold these, in the order `(ρ, ug, ũ, B)`.
- `lazy`: `true` leaves the cells in the memory-mapped dump files and converts each one when it is read (same values),
  so nothing is held in memory per cell: for [`resample`](@ref) of dumps too large to load. Reading the same cell again
  converts it again.
- `M_unit`, `MBH`: physical units (masses), each optional, as for [`load_iharm`](@ref) (the dumps store none).

# Returns
- `GRMHDSnapshot` whose `R` is the smallest rotation taking `spin_axis` to +z.
"""
function load_hamr(dir::AbstractString; rcyl, spin_axis, rmin = nothing, rmax = nothing, fields = (:ρ, :ũ, :B),
                   lazy = false, M_unit = nothing, MBH = nothing)
    ks = _fluid_keys(fields)
    Rv = _hamr_rotation(spin_axis)
    par = _hamr_parameters(joinpath(dir, "parameters"))
    coords = _hamr_coords(par.layout, rcyl, par)
    blocks = _hamr_blocks(dir, par)
    (; bs, nb, dx) = par
    startx = SVector{3,Float64}(par.startx)
    ext0 = SVector{3,Float64}(dx .* bs)

    # whole blocks whose radial extent overlaps the range
    rsel = something(rmin, 0)..something(rmax, Inf)
    rgrid = exp(startx[1])..exp(startx[1] + nb[1]*bs[1]*dx[1])
    r_extent = rsel ∩ rgrid
    isempty(r_extent) && throw(ArgumentError("no grid radii in [$rmin, $rmax]; the grid spans r = $(leftendpoint(rgrid)) … $(rightendpoint(rgrid))"))
    redge(b, c) = exp(startx[1] + c*bs[1]*dx[1]/2^b.level[1])
    sel = filter(b -> !isempty((redge(b, b.coord[1])..redge(b, b.coord[1] + 1)) ∩ rsel), blocks)
    level = map(SVector{3,Int32}, sel.level)
    coord = map(SVector{3,Int32}, sel.coord)
    grid = BlockGrid(coords, level, coord, nb, startx, ext0, r_extent)

    records = _hamr_records(collect(sel.cells), level, coord, startx, ext0, bs, coords, Rv, par.a, ks)
    GRMHDSnapshot(NamedDimsArray(lazy ? records : _tcollect(records), (:φ, :θ, :r, :block)), grid, Rv, par.a, par.gam, par.t, _in_msun(M_unit), _in_msun(MBH))
end

# The blocks' stored cells `cells[b]` (memory-mapped, φ, θ, r) as one read-only `(φ, θ, r, block)` array of the records of
# the fields `ks`: reading an element converts that cell to KS at its own centre, in `Float64`, and gives it in the dump
# precision. Nothing is held per cell; the geometry of the (θ, r) centres and (sin φ, cos φ) are held once per distinct
# block footprint in (r, θ) and in φ, so blocks refined only in φ, or stacked along it, share them.
function _hamr_records(cells, level, coord, startx, ext0, bs, coords, Rv, a, ks)
    z = (ρ = 0.0, ug = 0.0, ũ = zero(SVector{3,Float64}), B = zero(SVector{3,Float64}))[ks]
    E = typeof(z)
    Rec = typeof(map(x -> Float32.(x), z))
    R = _rotation(Rv)
    X(d, l, i) = _cell_center(startx[d], ext0[d], bs[d], l, i)
    geo = _shared(map((l, c) -> (l[1], l[2], c[1], c[2]), level, coord)) do (l1, l2, c1, c2)
        [_hamr_center_geometry(E, coords, X(1, l1, c1*bs[1] + i), X(2, l2, c2*bs[2] + j)) for j in 0:bs[2]-1, i in 0:bs[1]-1]
    end
    φs = _shared(((l, c),) -> map(k -> sincos(X(3, l, c*bs[3] + k)), 0:bs[3]-1), map((l, c) -> (l[3], c[3]), level, coord))
    # inlined into the caller's loop: a call per cell costs a quarter of the conversion
    @inline record(I) = @inbounds ((k, j, i, b) = Tuple(I); convert(Rec, _hamr_ks(ltoh.(cells[b][k, j, i]), geo[b][j, i], φs[b][k], R, a, E)))
    mapview(record, CartesianIndices((bs[3], bs[2], bs[1], length(cells))))
end

# `f(key)` of every key, computed once per distinct key (threaded) and shared among equal keys.
function _shared(f, keys)
    u = unique(keys)
    vals = Dict(zip(u, tmap(f, u)))
    map(k -> vals[k], keys)
end

# A `(φ, θ, r, block)` array as an `Array`, block by block on all threads.
function _tcollect(A)
    out = similar(A)
    tforeach(b -> copyto!(view(out, :, :, :, b), view(A, :, :, :, b)), axes(A, 4))
    out
end

# `(; J, r, sθ, cθ)` at native (X1, X2) for `_hamr_ks`; `nothing` for scalar fields only, which need none.
_hamr_center_geometry(::Type{<:NamedTuple{<:Any, <:Tuple{Vararg{Real}}}}, coords, X1, X2) = nothing
function _hamr_center_geometry(::Type, coords, X1, X2)
    r, θ = bl_coord(coords, X1, X2)
    sθ, cθ = sincos(θ)
    (; J = jacobian_spatial(coords, X1, X2), r, sθ, cθ)
end

const _HAMR_SPIN_AXES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1))

# `Val` of the smallest rotation taking the grid direction `spin_axis` to +z (Rodrigues, k = a × ẑ), integer for these axes.
function _hamr_rotation(spin_axis)
    t = Tuple(spin_axis)
    t == (0, 0, -1) && throw(ArgumentError(
        "spin_axis = $spin_axis: no unique smallest rotation takes -z to +z (any half turn about a horizontal axis does)"))
    t ∈ _HAMR_SPIN_AXES || throw(ArgumentError("spin_axis = $spin_axis: must be one of $(join(_HAMR_SPIN_AXES, ", "))"))
    a = SVector{3,Int}(t)
    k = cross(a, SVector(0, 0, 1))
    K = SMatrix{3,3}(0, k[3], -k[2], -k[3], 0, k[1], k[2], -k[1], 0)
    Val(one(SMatrix{3,3,Int}) + K + (K*K) .÷ (1 + a[3]))
end

# One stored cell: rho, ug, u^0..3, B^1..3, little-endian float32.
const HAMRCell = SVector{9,Float32}

# Stored cell `p` with KS components at its center (geometry `gc`, (sin φ, cos φ) of its φ), as the record type `E` of
# the requested fields. Only the selected thunks run (`gc` is `nothing` for scalars alone); selecting by the static `K` keeps it
# type-stable. u^t is unchanged: the native↔KS Jacobian has a trivial t row/column. ũ takes the spin-frame metric at the
# center's spin-frame direction n.
function _hamr_ks(p::HAMRCell, gc, (sφ, cφ), R, a, ::Type{E}) where {K, E<:NamedTuple{K}}
    fs = (ρ = () -> p[1],
          ug = () -> p[2],
          ũ = () -> let n = R*SVector(gc.sθ*cφ, gc.sθ*sφ, gc.cθ)
              gammie_uprim(SVector(p[3], (gc.J*p[SVector(4, 5, 6)])...), _ks_gcov_sq(gc.r, n[3]^2, n[1]^2 + n[2]^2, a))
          end,
          B = () -> gc.J*p[SVector(7, 8, 9)])
    E(map(f -> f(), NamedTuple{K}(fs)))
end

struct HAMROldLayout end
struct HAMRNewLayout end

# H-AMR `parameters` (little-endian): a 264-byte header shared by both layouts, then either (old) i32[nmax] REFINED and
# i32[nmax] ACTIVE, or (new) an i32 triple (block id, time level, node) per active block in dump order.
# `dx` is the level-0 cell spacing recomputed from the grid extent, as H-AMR's own readers do.
function _hamr_parameters(path)
    open(path) do io
        rd(T) = ltoh(read(io, T))
        rdi() = Int(rd(Int32))
        t = rd(Float64)
        skip(io, 4); n_active_total = rdi(); skip(io, 4)    # n_active, nstep
        skip(io, 3*8 + 2*4 + 8 + 4)                         # Dtd, Dtl, Dtr, dump_cnt, rdump_cnt, dt, failed
        bs = ntuple(_ -> rdi(), 3); nmax = rdi(); nb = ntuple(_ -> rdi(), 3)
        startx = ntuple(_ -> rd(Float64), 3); dxstored = ntuple(_ -> rd(Float64), 3)
        skip(io, 8)                                         # tf
        a = rd(Float64); gam = rd(Float64); skip(io, 8)     # cour
        Rin = rd(Float64); Rout = rd(Float64); R0 = rd(Float64)
        @assert position(io) == 196

        old = filesize(path) == 264 + 8nmax
        old || filesize(path) == 264 + 12n_active_total || throw(ArgumentError(
            "$path: size $(filesize(path)) matches no H-AMR `parameters` layout: old 264 + 8·nmax = $(264 + 8nmax), new 264 + 12·n_active_total = $(264 + 12n_active_total)"))
        # the loader assumes r = exp(X1) (R0 = 0) starting at Rin, and an equatorially symmetric X2 grid inside [-1, 1]
        R0 == 0 || throw(ArgumentError("$path: R0 = $R0, only R0 = 0 (r = exp(X1)) is supported"))
        exp(startx[1]) ≈ Rin || throw(ArgumentError("$path: grid start X1 = $(startx[1]) is inconsistent with Rin = $Rin"))
        -1 < startx[2] < 0 || throw(ArgumentError("$path: X2 grid start $(startx[2]) is not in (-1, 0)"))
        dx = ((log(Rout) - log(Rin))/(bs[1]*nb[1]), -2startx[2]/(bs[2]*nb[2]), 2π/(bs[3]*nb[3]))
        # the new layout stores half the level-0 spacing
        all(map((s, d) -> s ≈ (old ? d : d/2), dxstored, dx)) ||
            throw(ArgumentError("$path: stored dx = $dxstored is inconsistent with the grid extent (level-0 spacing $dx)"))
        common = (; t, bs, nb, nmax, startx, dx, a, gam)

        if old
            # no physics flags here: the old layout's i32 at byte 256 is something else, e.g. 1, which would read as RAD_M1
            seek(io, 264 + 4nmax)
            active = ltoh.(read!(io, Vector{Int32}(undef, nmax))) .== 1
            count(active) == n_active_total || throw(ArgumentError("$path: $(count(active)) ACTIVE blocks ≠ n_active_total = $n_active_total"))
            (; common..., layout = HAMROldLayout(), ids = findall(active) .- 1)
        else
            # physics flags (RAD_M1, RESISTIVE, …): any set adds per-cell variables, which the loader does not read
            seek(io, 256); flags = rdi()
            flags == 0 || throw(ArgumentError("$path: physics flags $flags (extra per-cell variables) are not supported"))
            seek(io, 264)
            trip = Int.(ltoh.(read!(io, Matrix{Int32}(undef, 3, n_active_total))))
            (; common..., layout = HAMRNewLayout(), ids = trip[1, :], nodes = trip[3, :])
        end
    end
end

# Native coordinates from `rcyl`; cylindrification is supported for the old layout only (its corner x20 assumes one θ level).
_hamr_coords(_, ::Nothing, par) = HAMRSph()
_hamr_coords(::HAMROldLayout, rcyl::Real, par) = HAMRCyl(startx1 = par.startx[1], x10 = log(rcyl), x20 = -1 + 1/(par.nb[2]*par.bs[2]))
_hamr_coords(::HAMRNewLayout, rcyl::Real, par) = throw(ArgumentError("rcyl = $rcyl: cylindrified θ is not supported for the new H-AMR layout, pass rcyl = nothing"))

# The numbers N of the files `<prefix>N` in `dir`, sorted.
function _numbered(dir, prefix)
    re = Regex("^$prefix(\\d+)\$")
    sort(filtermap(f -> (m = match(re, f); isnothing(m) ? nothing : parse(Int, m[1])), readdir(dir)))
end

# Active blocks in dump order: refinement levels and coordinates per direction (r, θ, φ), and stored cells (memory-mapped,
# indexed φ, θ, r).
function _hamr_blocks(dir, par)
    (; bs, nb, ids) = par
    geom = _hamr_block_geometry(par.layout, dir, par)

    # dump files new_dump0, new_dump1, …: each holds a whole number of blocks, consecutive in dump order
    nums = _numbered(dir, "new_dump")
    nums == 0:length(nums) - 1 || throw(ArgumentError("$dir: new_dump files are not numbered 0, 1, … contiguously: $nums"))
    blockbytes = prod(bs)*sizeof(HAMRCell)
    locs = flatmap(nums) do u
        path = joinpath(dir, "new_dump$u")
        nblk, rem = divrem(filesize(path), blockbytes)
        rem == 0 || throw(ArgumentError("$path: size $(filesize(path)) is not a multiple of the block size $blockbytes"))
        cells = Mmap.mmap(path, Array{HAMRCell,4}, (reverse(bs)..., nblk))
        map(q -> (node = u, cells = view(cells, :, :, :, q)), 1:nblk)
    end
    length(locs) == length(ids) || throw(ArgumentError("$dir: new_dump files hold $(length(locs)) blocks ≠ $(length(ids)) active"))
    _hamr_check_nodes(par.layout, par, locs, dir)

    blocks = StructArrays.StructArray(map((id, g, loc) -> (; id, g.level, g.coord, loc.cells), ids, geom, locs))
    all(b -> all(d -> b.level[d] ≥ 0 && 0 ≤ b.coord[d] < nb[d]*2^b.level[d], 1:3), blocks) ||
        throw(ArgumentError("$dir: block coordinates out of range for their refinement levels"))
    # paint every block onto the finest-level grid, in block units: each slot must be covered exactly once
    L = ntuple(d -> maximum(b -> b.level[d], blocks), 3)
    cover = zeros(Int, nb .* 2 .^ L)
    foreach(b -> cover[ntuple(d -> _relevel(b.coord[d]:b.coord[d], L[d] - b.level[d]) .+ 1, 3)...] .+= 1, blocks)
    all(isone, cover) || throw(ArgumentError("$dir: active blocks do not tile the grid exactly once"))
    blocks
end

# New layout: `parameters` lists each block's node, i.e. its new_dump file.
_hamr_check_nodes(::HAMROldLayout, par, locs, dir) = nothing
_hamr_check_nodes(::HAMRNewLayout, par, locs, dir) = par.nodes == map(l -> l.node, locs) ||
    throw(ArgumentError("$dir: block nodes in `parameters` disagree with the new_dump file sizes"))

# Old layout: metadata in `dir/grid`, 36 i32 per block: 0 ACTIVE, 1 LEVEL, 2 REFINED, 3-5 COORD1..3, …
function _hamr_block_geometry(::HAMROldLayout, dir, par)
    gpath = joinpath(dir, "grid")
    recs = _hamr_grid_records(gpath, par.nmax, par.ids)
    all(isone, recs[1, :]) || throw(ArgumentError("$gpath: ACTIVE flags disagree with parameters"))
    map(g -> (level = (0, 0, g[2]), coord = (g[4], g[5], g[6])), eachcol(recs))
end

# New layout: metadata in the run's `gdumps/grid`, `grid1`, …: i32 3-5 COORD1..3, 110-112 LEVEL1..3 per block.
# Its ACTIVE flags are those of the time the grid was written, not of this dump.
function _hamr_block_geometry(::HAMRNewLayout, dir, par)
    gpath = joinpath(dirname(rstrip(dir, '/')), "gdumps", "grid")
    recs = _hamr_grid_records(gpath, par.nmax, par.ids)
    map(g -> (level = (g[111], g[112], g[113]), coord = (g[4], g[5], g[6])), eachcol(recs))
end

# The records `ids` (0-based) of an H-AMR grid file `gpath`, continued in the parts `gpath1`, `gpath2`, …: an i32 nmax
# header, then nmax records of nv i32 each, every part holding whole records. Returns the nv × length(ids) Int matrix.
function _hamr_grid_records(gpath, nmax, ids)
    isfile(gpath) || throw(ArgumentError("H-AMR grid file $gpath not found"))
    nums = _numbered(dirname(gpath), basename(gpath))
    nums == 1:length(nums) || throw(ArgumentError("$gpath: its parts 1, 2, … are not numbered contiguously: $nums"))
    paths = [gpath; map(u -> "$gpath$u", nums)]
    head = [4; zeros(Int, length(nums))]                 # bytes before the first record of each part
    sizes = filesize.(paths) .- head
    nv, rem = divrem(sum(sizes), 4nmax)
    rem == 0 || throw(ArgumentError("$gpath: total size $(sum(sizes) + 4) ≠ 4 + 4·nv·nmax for nmax = $nmax"))
    all(s -> s % 4nv == 0, sizes) || throw(ArgumentError("$gpath: its parts of sizes $sizes do not each hold whole records of $nv i32"))
    n = open(io -> ltoh(read(io, Int32)), gpath)
    n == nmax || throw(ArgumentError("$gpath: nmax = $n ≠ $nmax from parameters"))
    firstid = cumsum([0; sizes[1:end-1] .÷ 4nv])         # first record of each part
    recs = map((path, h, sz) -> Mmap.mmap(path, Matrix{Int32}, (nv, sz ÷ 4nv), h), paths, head, sizes)
    stack(ids) do id
        p = searchsortedlast(firstid, id)
        Int.(ltoh.(view(recs[p], :, id - firstid[p] + 1)))
    end
end

"""
    resample(snapshot; maxlevel=(;))

The snapshot of a [`BlockGrid`](@ref) on a uniform [`TensorGrid`](@ref), at one refinement level per direction: the
finest level among its blocks, capped by `maxlevel`. The radial cells are those of that level whose centres lie in the
grid's `r_extent`; θ and φ span the whole grid.

Each output cell is the average of the stored cells it overlaps, weighted by the overlap in native coordinates: a coarser
or equal stored cell is copied into every output cell it covers, finer ones are averaged in the fluid's own precision.
Without caps every output cell is a copy of one stored cell. Throws if an output cell reaches beyond the snapshot's
blocks.

# Arguments
- `snapshot`: `GRMHDSnapshot` on a `BlockGrid`, e.g. from [`load_hamr`](@ref).
- `maxlevel`: per-direction caps on the output refinement level, a `NamedTuple` with any of the keys `r`, `θ`, `φ`;
  each a nonnegative integer, or `nothing` for no cap.

# Returns
- `GRMHDSnapshot` on a `TensorGrid`, `fluid` indexed `(:φ, :θ, :r)`, with the same fields, `R` and scalars.
"""
function resample(snap::GRMHDSnapshot{<:Any, <:BlockGrid}; maxlevel::NamedTuple = (;))
    keys(maxlevel) ⊆ (:r, :θ, :φ) || throw(ArgumentError("maxlevel keys must be among (:r, :θ, :φ), got $(keys(maxlevel))"))
    all(l -> isnothing(l) || (l isa Integer && l ≥ 0), maxlevel) ||
        throw(ArgumentError("maxlevel values must be nonnegative integers or nothing, got $maxlevel"))
    g = snap.grid
    A = parent(snap.fluid)
    bs = reverse(size(A)[1:3])
    nb = size(g.table) .>> Tuple(g.lmax)
    tl = map((L, k) -> Int(min(something(get(maxlevel, k, nothing), L), L)), Tuple(g.lmax), (:r, :θ, :φ))
    X(d, i) = _cell_center(g.startx[d], g.ext0[d], bs[d], tl[d], i)
    n = nb .* bs .<< tl

    # 0-based output radial cells; contiguous since r grows with the index
    r_prof = map(i -> first(bl_coord(g.coords, X(1, i), X(2, 0))), 0:n[1]-1)
    i1 = findfirst(∈(g.r_extent), r_prof); i2 = findlast(∈(g.r_extent), r_prof)
    isnothing(i1) && throw(ArgumentError("no radial cell centres at level $(tl[1]) in r = $(g.r_extent)"))
    ir = i1-1:i2-1
    # their radial span must lie within the blocks: every table slot it meets is filled
    slots = map(i -> i ÷ bs[1] + 1, _relevel(ir, g.lmax[1] - tl[1]))
    all(!iszero, view(g.table, first(slots):last(slots), :, :)) || throw(ArgumentError(
        "the radial cells at level $(tl[1]) with centres in r = $(g.r_extent) reach beyond the blocks of the snapshot"))
    th_grid = [last(bl_coord(g.coords, X(1, i), X(2, j))) for i in ir, j in 0:n[2]-1]

    outs = Array{eltype(A)}(undef, n[3], n[2], length(ir))
    rcells(b) = _relevel(_cells(g.coord[b][1], bs[1]), tl[1] - g.level[b][1])
    iscopy(b) = all(≥(0), tl .- Tuple(g.level[b]))
    rel = filter(b -> !isempty(rcells(b) ∩ ir), eachindex(g.level))
    # sums for averaged cells, in the fluid's precision; weights add to 1 per output cell since blocks tile, `w > 0` marks them
    z = merge((; w = zero(promote_type(map(eltype, fieldtypes(eltype(A)))...))), _zero(eltype(A)))
    # each task owns whole radial chunks of the output (a few per thread, for balance), so no two tasks write the same cell
    @tasks for cr in chunks(ir; n = 4Threads.nthreads())
        cbs = filter(b -> !isempty(rcells(b) ∩ cr), rel)
        ro = first(cr) - first(ir)
        sums = all(iscopy, cbs) ? nothing : fill(z, n[3], n[2], length(cr))
        foreach(b -> _scatter!(iscopy(b) ? outs : sums, ro, view(A, :, :, :, b), g.level[b], g.coord[b], tl, cr), cbs)
        isnothing(sums) || foreach(CartesianIndices(sums)) do I
            k, j, i = Tuple(I)
            iszero(sums[I].w) || (outs[k, j, i + ro] = convert(eltype(outs), NamedTuple{fieldnames(eltype(outs))}(sums[I])))
        end
    end
    GRMHDSnapshot(NamedDimsArray(outs, (:φ, :θ, :r)), TensorGrid(r_prof[ir .+ 1], th_grid, X(3, 0), g.ext0[3]/(bs[3] << tl[3])),
                  snap.R, snap.spin, snap.gam, snap.t, snap.M_unit, snap.MBH)
end

# The cells `B` (φ, θ, r) of a block at level `l` and position `c` into those output cells at levels `tl` they overlap
# whose radial index is in `cr` (radial index local to `cr`), each weighted by its overlap.
function _scatter!(sink, ro, B, l, c, tl, cr)
    bs = reverse(size(B))
    s = tl .- Tuple(l)
    w = exp2(sum(min.(s, 0)))
    o = Tuple(c) .* bs
    for i in _relevel(cr, -s[1]) ∩ _cells(c[1], bs[1]), jl in 1:bs[2], kl in 1:bs[3]
        x = B[kl, jl, i - o[1] + 1]
        j = o[2] + jl - 1; k = o[3] + kl - 1
        for it in _relevel(i:i, s[1]) ∩ cr, jo in _relevel(j:j, s[2]), ko in _relevel(k:k, s[3])
            @inbounds _put!(sink, ro, ko + 1, jo + 1, it - first(cr) + 1, x, w)
        end
    end
end

# A stored record `x` of weight `w` into the output records (radial offset `ro`), copied, or into the sums, accumulated
# with its weight in the sums' precision (exact: `w` is a power of two).
Base.@propagate_inbounds _put!(outs::AbstractArray{R}, ro, k, j, i, x::R, w) where {R} = outs[k, j, i + ro] = x
Base.@propagate_inbounds function _put!(sums::AbstractArray, ro, k, j, i, x, w)
    s = sums[k, j, i]
    ws = oftype(s.w, w)
    sums[k, j, i] = map((y, v) -> y + ws*v, s, merge((; w = one(ws)), x))
end

"""
    r_min(snapshot)

Minimum radial grid coordinate.

# Arguments
- `snapshot`: Loaded `GRMHDSnapshot`, or a `GRMHDSequence`.
"""
r_min(s::_SnapshotOrSequence) = leftendpoint(r_extent(s.grid))

"""
    r_max(snapshot)

Maximum radial grid coordinate.

# Arguments
- `snapshot`: Loaded `GRMHDSnapshot`, or a `GRMHDSequence`.
"""
r_max(s::_SnapshotOrSequence) = rightendpoint(r_extent(s.grid))

# The grid interface: `r_extent(grid)`, the radial interval with data; `grid_sample(grid, A, q)`; `_grid_zero(grid, A, q)`,
# the out-of-grid record, of the type `grid_sample` returns inside at q; `_map_cells(f, grid, snap, foreach_r)`.
"""
    grid_sample(grid, A, q)

The value at the grid-frame Cartesian point `q` of the array `A` of cell values, numbers or fluid records in grid
components. On a [`TensorGrid`](@ref), `A` has the named dims `(φ, θ, r)` and is interpolated; on a [`BlockGrid`](@ref),
the dims `(φ, θ, r, block)`, and the value is the nearest cell's. `nothing` outside the grid.
"""
function grid_sample end

r_extent(g::TensorGrid) = g.r_extent
r_extent(g::BlockGrid) = g.r_extent

# GPU-safe searchsortedlast.
@inline function bsearchlast(a, x)
    lo = 1; hi = length(a)
    @inbounds while lo < hi
        mid = (lo + hi + 1) >> 1
        a[mid] ≤ x ? (lo = mid) : (hi = mid - 1)
    end
    return lo
end

# Avoids a device view.
@inline function bsearchlast_row(a, ir, x, n)
    lo = 1; hi = n
    @inbounds while lo < hi
        mid = (lo + hi + 1) >> 1
        a[ir, mid] ≤ x ? (lo = mid) : (hi = mid - 1)
    end
    return lo
end

# Trilinear stencil at Cartesian (x,y,z): bracket indices + weights, field-independent.
# `n3` = φ count (same for every field). Returns `nothing` outside the radial grid.
@inline function _sample_stencil(g::TensorGrid, n3, x, y, z)
    r = sqrt(x^2 + y^2 + z^2)
    (r < leftendpoint(r_extent(g)) || r > rightendpoint(r_extent(g))) && return nothing
    θ = acos(clamp(z/r, -one(r), one(r)))
    φ = atan(y, x)
    n2 = size(g.th_grid, 2)

    i = clamp(bsearchlast(g.r_prof, r), 1, length(g.r_prof) - 1)
    ti = (r - g.r_prof[i])/(g.r_prof[i+1] - g.r_prof[i])
    # Keep NamedDims indices homogeneous for Metal.
    fk = (φ - g.φ0)/g.dφ
    k0 = unsafe_trunc(Int, floor(fk)); tk = fk - k0
    k = mod(k0, n3) + 1; kp = mod(k0 + 1, n3) + 1

    θbracket(ir) = @inbounds begin
        j = clamp(bsearchlast_row(g.th_grid, ir, θ, n2), 1, n2 - 1)
        a = g.th_grid[ir, j]
        (j, clamp((θ - a)/(g.th_grid[ir, j+1] - a), zero(θ), one(θ)))
    end
    ji, tji = θbracket(i); jp, tjp = θbracket(i + 1)
    return (; i, ti, k, kp, tk, ji, tji, jp, tjp)
end

# Elements are numbers, SVectors, or NamedTuple records of those (interpolated field by field).
@inline _lerp(a, b, t) = a*(1 - t) + b*t
@inline _lerp(a::NamedTuple{K}, b::NamedTuple{K}, t) where {K} = map((x, y) -> _lerp(x, y, t), a, b)

# Not `zero`: Base has no `zero(::Type{<:NamedTuple})`, and defining one would be piracy.
_zero(::Type{T}) where {T} = zero(T)
_zero(::Type{T}) where {T<:NamedTuple} = T(map(_zero, fieldtypes(T)))

# Apply a precomputed stencil to a field array.
@inline function _apply_stencil(st, A)
    face(ir, jj, tj) = @inbounds _lerp(_lerp(A[φ=st.k, θ=jj, r=ir], A[φ=st.k, θ=jj+1, r=ir], tj),
                                       _lerp(A[φ=st.kp, θ=jj, r=ir], A[φ=st.kp, θ=jj+1, r=ir], tj), st.tk)
    _lerp(face(st.i, st.ji, st.tji), face(st.i + 1, st.jp, st.tjp), st.ti)
end

@inline function grid_sample(g::TensorGrid, A, q)
    st = _sample_stencil(g, size(A, :φ), q...)
    st === nothing ? nothing : _apply_stencil(st, A)
end

# `_lerp` with a weight of the stencil's type promotes the zero as interpolation does (Float32 field → Float64);
# the stencil weights are in the precision of q and the grid together
@inline _grid_zero(g::TensorGrid, A, q) = (z0 = _zero(eltype(A));
    _lerp(z0, z0, one(promote_type(eltype(q), eltype(g.r_prof), eltype(g.th_grid), typeof(g.φ0)))))

# x mod 2π in x's own precision.
@inline _wrap2π(x) = (t = 2*oftype(x, π); x - t*floor(x/t))

# 0-based index of the cell of size h holding offset x, minus o, clamped into 0:n-1. Int32: GPUs emulate 64-bit integers;
# o and n are within array sizes, so `% Int32` is exact.
@inline _cell_index(x, h, o, n) = clamp(unsafe_trunc(Int32, floor(x/h)) - o % Int32, zero(Int32), (n - 1) % Int32)

# Nearest cell: the record of the cell holding q, its indices clamped into the block (points beyond the θ range, round-off
# at block faces). `nothing` also for a slot without a block.
@inline function grid_sample(g::BlockGrid, A, q)
    r = sqrt(q[1]^2 + q[2]^2 + q[3]^2)
    (r < leftendpoint(r_extent(g)) || r > rightendpoint(r_extent(g))) && return nothing
    # not `hypot`: Base computes it for Float32 in Float64
    X1, X2 = native_coord(g.coords, r, atan(sqrt(q[1]^2 + q[2]^2), q[3]))
    x = (X1 - g.startx[1], X2 - g.startx[2], _wrap2π(atan(q[2], q[1]) - g.startx[3]))
    e = Tuple(g.ext0)
    # 32-bit shifts: GLSL has no 64-bit integers
    s = map((xd, ed, L, n) -> _cell_index(xd, ed/(one(Int32) << (L % UInt32)), 0, n), x, e, Tuple(g.lmax), size(g.table))
    b = @inbounds g.table[(s .+ 1)...]
    iszero(b) && return nothing
    l = @inbounds g.level[b]; c = @inbounds g.coord[b]
    bs = (size(A, 3), size(A, 2), size(A, 1))
    i, j, k = map((xd, ed, ld, cd, n) -> _cell_index(xd, ed/((n % Int32) << (ld % UInt32)), cd*n, n), x, e, Tuple(l), Tuple(c), bs)
    @inbounds A[k+1, j+1, i+1, b]
end

_grid_zero(g::BlockGrid, A, q) = _zero(eltype(A))

_rotation(::Val{M}) where {M} = M

# (cos φ, sin φ) of p's azimuth and its cylindrical radius; on the z axis φ = atan(p[2], p[1]) ∈ {0, ±π} by the signs
# of zero, as in `_sample_stencil`
@inline function _azimuth(p)
    ρ = sqrt(p[1]^2 + p[2]^2)
    ρ > 0 ? (p[1]/ρ, p[2]/ρ, ρ) : (copysign(one(ρ), p[1]), zero(ρ), ρ)
end

# Grid vector components (r, θ, φ) → spin-frame ones at a point of spin-frame geometry `fr`: its unit direction n, and
# eθ, eφs the spin-frame Cartesian vectors of the grid's ∂θ/r and ∂φ/r there. r is shared. On the spin axis θ′ is taken
# along φ′ = atan(n[2], n[1]) ∈ {0, ±π} and the φ′ component, singular there, is 0. Scalars (ρ, ug) are unchanged.
@inline _tospin(x::Number, fr) = x
@inline function _tospin(V::SVector{3}, fr)
    (; n, eθ, eφs) = fr
    w = V[2]*eθ + V[3]*eφs
    s2 = n[1]^2 + n[2]^2
    # the axis case as selects, not an early return: that branch costs ~8% in GPU ray tracing
    ax = iszero(s2)
    is = 1/sqrt(ax ? one(s2) : s2)
    vθ = ax ? n[3]*copysign(one(s2), n[1])*w[1] : (n[3]*(n[1]*w[1] + n[2]*w[2]) - s2*w[3])*is
    vφ = ax ? zero(s2) : (n[1]*w[2] - n[2]*w[1])*is^2
    SVector(V[1], vθ, vφ)
end

# The zero of the type `_tospin` gives at the spin-frame point p (its frame is in p's precision).
@inline _tospin_zero(x::Number, p) = x
@inline _tospin_zero(V::SVector{3}, p) = zero(SVector{3,promote_type(eltype(V), eltype(p))})

# Geometry `(; r, n, eθ, eφs)` for `_tospin` at the spin-frame point p = R·q, from Cartesian coordinates (no trig: acos
# loses accuracy near the axis)
@inline function _sample_frame(R, p, q)
    r = sqrt(q[1]^2 + q[2]^2 + q[3]^2)
    c, s, ρ = _azimuth(q)
    (; r, n = p/r, eθ = R*SVector(q[3]/r*c, q[3]/r*s, -ρ/r), eφs = R*SVector(-q[2], q[1], zero(r))/r)
end

"""
    sample(snapshot, x, y, z)

The fluid record at the spin-frame Cartesian position `(x, y, z)`: trilinearly interpolated field by field on a
[`TensorGrid`](@ref), the nearest cell's on a [`BlockGrid`](@ref).

# Arguments
- `snapshot`: Loaded `GRMHDSnapshot`, with any subset of the fluid fields.
- `x`, `y`, `z`: spin-frame Cartesian coordinates in gravitational radii.

# Returns
- Record with the keys of `snapshot.fluid`, e.g. `(; ρ, ug, ũ, B)`, vectors in spin-frame Kerr-Schild components; on a
  `TensorGrid` in the precision of the grid promoted with the point's, on a `BlockGrid` scalars in the fluid precision
  and vectors promoted to the point's; zeros of the same type outside the grid.
"""
@inline sample(s::GRMHDSnapshot, x, y, z) = _sample(s.grid, s.R, s.fluid, x, y, z)

"""
    sample(sequence, x, y, z, t, Nearest())

The fluid record at the spin-frame Cartesian position `(x, y, z)` and time `t`: `sample(snapshot, x, y, z)` of the
snapshot nearest in time, the earlier of two equally near; before the first or after the last time, that snapshot.
"""
@inline sample(s::GRMHDSequence, x, y, z, t, ::Nearest) = _sample(s.grid, s.R, view(s.fluid, t = _nearest(s.t, t)), x, y, z)

"""
    snapshot(sequence, t, Nearest())

The [`GRMHDSnapshot`](@ref) of `sequence` at time `t`: its snapshot nearest in time, as [`sample`](@ref) takes it, a view
of the sequence's fluid.
"""
snapshot(s::GRMHDSequence, t, ::Nearest) = let i = _nearest(s.t, t)
    GRMHDSnapshot(view(s.fluid, t = i), s.grid, s.R, s.spin, s.gam, s.t[i], s.M_unit, s.MBH)
end

# `sample` of the records `fluid` on `grid`, the spin frame turned by `Rv` from the grid's.
@inline function _sample(grid, Rv, fluid, x, y, z)
    R = _rotation(Rv)
    p = SVector(x, y, z)
    q = R'*p
    v = grid_sample(grid, fluid, q)
    # Not converted: the frame is NaN at r = 0.
    v === nothing && return map(c -> _tospin_zero(c, p), _grid_zero(grid, fluid, q))
    fr = _sample_frame(R, p, q)
    map(c -> _tospin(c, fr), v)
end

# Index of the time in the increasing `ts` nearest to t, the earlier of two equally near. GPU-safe.
@inline function _nearest(ts, t)
    i = bsearchlast(ts, t)
    @inbounds i < length(ts) && ts[i+1] - t < t - ts[i] ? i + 1 : i
end

include("physics.jl")

Adapt.adapt_structure(to, g::TensorGrid) =
    TensorGrid(Adapt.adapt(to, g.r_prof), g.r_extent, Adapt.adapt(to, g.th_grid), g.φ0, g.dφ)

Adapt.adapt_structure(to, g::BlockGrid) = BlockGrid(g.coords, Adapt.adapt(to, g.table), g.lmax,
    Adapt.adapt(to, g.level), Adapt.adapt(to, g.coord), g.startx, g.ext0, g.r_extent)

Adapt.adapt_structure(to, s::GRMHDSnapshot) = GRMHDSnapshot(
    Adapt.adapt(to, s.fluid), Adapt.adapt(to, s.grid), s.R, s.spin, s.gam, s.t, s.M_unit, s.MBH)

Adapt.adapt_structure(to, s::GRMHDSequence) = GRMHDSequence(
    Adapt.adapt(to, s.fluid), Adapt.adapt(to, s.grid), s.R, s.spin, s.gam, Adapt.adapt(to, s.t), s.M_unit, s.MBH)

end

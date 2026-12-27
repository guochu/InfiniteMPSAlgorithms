# InfiniteMPSAlgorithms.jl

Symmetry-free infinite matrix-product-state (MPS) / matrix-product-operator
(MPO) tensor-network algorithms — a clean, dense implementation of the core
[MPSKit](https://github.com/QuantumKitHub/MPSKit.jl) algorithms.

Site tensors are plain `Array`s and all contractions are written with
`TensorOperations` (`@tensor`), so the package is easy to read, hack, and
extend.

## Features

- **Data structures** — `InfiniteCanonicalMPS` / `InfiniteCanonicalMPO` in the
  mixed canonical form (`AL` / `AR` / `C` / `AC` families with periodic
  indexing), mirroring MPSKit's `InfiniteMPS` layout.
- **Ground state** — single-site variational uniform MPS (`VUMPS`) and
  infinite DMRG (`IDMRG`) with Galerkin-residual convergence criteria,
  dynamic tolerances, and warm-started environments.
- **Time evolution** — single-site TDVP (`timestep` / `time_evolve`) and
  W^I / W^II time-evolution MPOs (`timeevompo`, after
  [arXiv:1407.1832](https://arxiv.org/abs/1407.1832)).
- **Iterative MPO algebra** — `mult` (MPO·MPS application and MPO·MPO
  composition), `hadamard` (elementwise product), and `compress` (bond
  reduction), all with *compute-on-the-fly* variational compression: the naive
  target family is never materialized and intermediate memory stays at the
  single-site level.
- **Observables** — MPO and local expectation values, two-point correlators,
  entanglement entropies and spectra.
- **Models** — transverse-field Ising, Heisenberg XXZ, Fermi-Hubbard.

## Installation

```julia
julia> using Pkg
julia> Pkg.add(path = "path/to/InfiniteMPSAlgorithms")
```

The package depends on `KrylovKit`, `MatrixAlgebraKit`, `TensorOperations`,
`LinearAlgebra`, `Random`, and `Printf`.

## Quick start

### Ground state (VUMPS / IDMRG)

```julia
using InfiniteMPSAlgorithms
using InfiniteMPSAlgorithms.Models        # model constructors (tfim_hamiltonian, …)

H = tfim_hamiltonian()                     # transverse-field Ising MPOHamiltonian

ψ, envs, ϵ = find_groundstate(H, VUMPS(D = 16))   # random ψ₀ with bond dimension 16
e = real(expectationvalue(ψ, H) / length(ψ))      # energy density
```

An explicit initial state works too (`alg.D` is ignored in that case):
`find_groundstate(ψ, H, VUMPS(D = 16))`.

Exact reference for J = h = 1: `e₀ = -4/π ≈ -1.2732395`.

### Time evolution (TDVP)

```julia
dt = 0.1
ψt, envs, history = time_evolve(ψ, H, 0.0:dt:1.0, TDVP(); verbosity = 1)
```

### Time-evolution MPOs (W^I / W^II)

```julia
W = timeevompo(H, -im * dt, WII())        # exp(-i·H·dt) as an InfiniteMPO
ψw, fidelity = mult(W, ψ)                  # apply it (exact, compute-on-the-fly)
```

### Iterative MPO algebra

The target bond dimension is carried by the algorithm object (`alg.D`); the
in-place twins take it from the provided initial guess `out` instead:

```julia
ψ′ = mult(W, ψ, VOMPS(D = 32))             # apply an MPO, compress to bond 32
W3 = mult(W1, W2, IDMRG(D = 12))           # compose two MPOs
h = hadamard(ψ1, ψ2, VOMPS(D = 16))        # elementwise product c1 .* c2
y = compress(ψ, VOMPS(D = 8))              # variational bond-dimension reduction
mult!(out, W, ψ, VOMPS(D = 4))             # in-place: D taken from `out` (alg.D ignored)
```

The strict (compression-free) constructions are the typed operators
`W1 * W2` / `W * ψ` / `hadamard(ψ1, ψ2)` on the raw `NonCanonicalIMPO`/`NonCanonicalIMPS`
containers (no canonicalization; `CanonicalIMPS`/`CanonicalIMPO` inputs are
not accepted — convert explicitly first), plus the two-argument canonical
form `mult(W, ψ)`（mpo·mpo 组合的规范代表即 `CanonicalIMPO(W1 * W2)`）.

### Observables

```julia
expectationvalue(ψ, H)                     # total energy over the unit cell
expectationvalue(ψ, (1,) => Sz())          # local ⟨Sz⟩
correlator(ψ, Sz(), Sz(), 1, 2:10)         # two-point correlators
entropy(ψ, 1)                              # entanglement entropy on bond 1
entanglement_spectrum(ψ, 1)
```

## Conventions

- **MPS tensors** are `(Dl, s, Dr)`; **MPO tensors** are `(wl, u, wr, d)`
  (bond indices in slots 1 and 3, aligned with TEMPO), where `u`/`d` are the
  operator row/column indices.
- **Mixed canonical form**: `AL[i]·C[i] = AC[i] = C[i-1]·AR[i]` with
  `Σ AL†·AL = Σ AR·AR† = 1`, all indices taken periodically (unit cell of
  length `N = length(ψ)`).
- **Operator values** live in the periodic trace representation:
  gauge transformations (including per-site phases) telescope away in
  `tr(∏ W[ℓ])`, so amplitudes are preserved exactly by the canonical storage.
- The compression routines report `overlap`, the ring-trace fidelity in
  `[0, N]`: `overlap ≈ N` means the result points in the same direction as the
  target.

## Function-name correspondence with MPSKit

Function names follow MPSKit 0.13 wherever possible; the concordance tests in
`test/mpskit/` compare results against MPSKit step by step (same initial
states, same parameters).

**Renamed**

| MPSKit | InfiniteMPSAlgorithms | remark |
|---|---|---|
| `InfiniteMPS` | `CanonicalIMPS` | mixed-canonical storage (`AL`/`AR`/`C`/`AC`), same layout |
| `InfiniteMPO` | `NonCanonicalIMPO` | dense MPO; bond indices in slots 1/3 (TEMPO order) |
| `MPOHamiltonian` | `SparseIMPO` | Jordan/Schur block-form Hamiltonian MPO |
| `JordanMPOTensor` | `SchurMPOTensor` | renamed (upper-triangular block tensor) |
| `expectation_value` | `expectationvalue` | |
| `approximate` | `mult` / `compress` | variational application/compression with compute-on-the-fly targets |
| `changebonds` / `changebonds!` | `changebond!` | uniform bond profile (zero-pad / truncate) |

**Same names** (semantics mirror MPSKit unless noted): `PeriodicVector`,
`PeriodicArray`, `find_groundstate`, `VUMPS`, `IDMRG`, `VOMPS`, `TDVP`,
`timestep`, `time_evolve`, `timeevompo`, `WI`, `WII`, `TaylorCluster`,
`environments`, `leftenv`, `rightenv`, `AC_hamiltonian`, `C_hamiltonian`,
`calc_galerkin`, `gaugefix!`, `regauge!`, `LeftCanonical`, `RightCanonical`,
`MixedCanonical`, `TransferMatrix`, `regularize!`, `correlator`, `entropy`,
`entanglement_spectrum`, `DynamicTol`, `updatetol`. Default parameters live
in the `Defaults` submodule: `using InfiniteMPSAlgorithms.Defaults`.

**Implemented here but not in MPSKit**

- **Iterative MPO algebra** (compute-on-the-fly, naive family never stored):
  `mult` / `mult!` (variational MPO·MPO composition and MPO·MPS application),
  `compress` / `compress!` (standalone bond reduction, MPO included), `hadamard` /
  `hadamard!` (elementwise product).
- **Strict algebra operators** (compression-free, mirroring MPSKit's naive
  `*`): `NonCanonicalIMPO * NonCanonicalIMPO`, `NonCanonicalIMPO * NonCanonicalIMPS`,
  `hadamard(::NonCanonicalIMPS, ::NonCanonicalIMPS)` on the raw `NonCanonicalIMPS`/`NonCanonicalIMPO`
  containers, plus `exact_add`; deterministic initial guesses
  `svdguess_mult` / `svdguess_hadamard` / `svdguess_compress`.
- **Exact mixed canonicalization & conversions**: `canonicalize(As,
  InfiniteOrthogonalize())` (single-sweep exact gauge fixing via
  boundary-eigenpair whitening + QR/LQ sweeps, Ref. PRB 78, 155117; MPS and
  MPO channels) returning `(ψ, err)` — the whitening-path truncation account
  (max relative discarded weight); plain representative of a canonical chain
  via `noncanonical(ψ::CanonicalIMPS)` / `noncanonical(W::CanonicalIMPO)`.
- **TEBD quantum gates** on infinite MPS: `apply!`, `swap!`, the unified
  `Gate` gate type + its `g.isunitary` flag (Hastings update, aligned with
  TEMPO/GTEMPO; single-site and two-site gates — FMA's N ≥ 3 block sweep is
  finite-only).
- **Superoperator layer**: `vectorize`, `devectorize`, `superoperator`.
- **Schur/Jordan helpers and models**: `tompotensor`, `tompotensors`,
  model constructors in the `Models` submodule
  (`using InfiniteMPSAlgorithms.Models`: `bulk_mpo`, `mpohamiltonian`,
  `tfim_hamiltonian`, `heisenberg_hamiltonian`, `heisenberg_xxz`,
  `fermi_hubbard`, Pauli/spin operators `σx`/`σy`/`σz`/`Sx`/`Sy`/`Sz`;
  MPSKit keeps models in MPSKitModels.jl). Schur level introspection
  `isidentitylevel` / `isemptylevel`（`InfiniteMPSAlgorithms.` 限定访问）.
- **Constructors and misc**: `randomimps`, `prodimps`, `identityimpo`,
  `randomimpo`, `fidelity`, `infidelity`, `renyi_entropy`,
  `contract_mpo_expval`, `push_env_left`, `push_env_right`.
- **Plain-`Array` tensor factorizations and truncation** (`tsvd`, `leftorth`,
  `rightorth`, `TruncateDim`, `truncrelerr`, ...), re-exported from
  FiniteMPSAlgorithms (same TEMPO `tensorops` lineage); MPSKit relies on
  TensorKit/MatrixAlgebraKit for these.

MPSKit features deliberately out of scope here: finite/window MPS,
quasiparticle excitations, two-site variants (`DMRG2`/`IDMRG2`/`TDVP2`),
`GradientGrassmann`, `TaylorCluster`, and dynamical DMRG.

## Relationship to MPSKit and TEMPO

Function names follow MPSKit wherever possible (`find_groundstate`,
`timestep`, `expectationvalue`, `correlator`, `gaugefix!`, ...), and the
algorithms are documented against their MPSKit counterparts. The low-level
tensor factorizations (`tsvd`, `leftorth`, `rightorth`) and truncation schemes
are provided by the sibling package FiniteMPSAlgorithms (same TEMPO
`tensorops` lineage) and re-exported here. Compared to MPSKit, this package:

- targets **plain dense arrays** instead of symmetry tensors;
- provides **iterative MPO arithmetic** (`mult` / `hadamard` / `compress`) with
  compute-on-the-fly compression;
- keeps the implementation deliberately small and self-contained.

## Testing

```julia
julia> Pkg.test()
```

The `test/mpskit/` concordance suite compares results against MPSKit step by
step (exact multiplication, ground states, environments and effective
Hamiltonians, finite-temperature purification). The `debug/` directory keeps
exploratory scratch scripts.

## Documentation

Documentation lives in `docs/` (Documenter.jl):

```julia
julia> cd("docs")
julia> using Pkg; Pkg.activate("."); Pkg.instantiate()
julia> include("make.jl")
```

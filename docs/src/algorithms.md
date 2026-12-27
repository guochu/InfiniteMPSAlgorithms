# Algorithms

All driver functions follow the MPSKit API shape: the **algorithm object is a
positional argument** (with a default), while data options (`envs`,
`verbosity`, `observer`, ...) are keyword arguments. The parameter objects are
lightweight `@kwdef` structs, so every field can be set by keyword at
construction:

```julia
VUMPS(tol = 1e-12, maxiter = 500, verbosity = 1)
```

Wrapping an inner solver in [`DynamicTol`](@ref) (the default for the
Krylov sub-solvers) activates the MPSKit-style dynamic tolerance update
`new_tol = clamp(ϵ·factor/√iter, min, max)`.

## Ground state

```julia
find_groundstate(operator, alg::Union{VUMPS,IDMRG}, [envs]) -> (ψ, envs, ϵ)
find_groundstate(ψ₀, operator, alg::Union{VUMPS,IDMRG},
                 envs = DMRGCache(ψ₀, operator); which = :SR) -> (ψ, envs, ϵ)
```

`alg.D` (required, `Int`) is the bond dimension. In the convenience form
(without `ψ₀`) a random initial state with `bonddim = alg.D` is generated via
`randomimps`, taking the physical dimensions and scalar type from
`operator`; when an explicit `ψ₀` is passed, `alg.D` is ignored and `ψ₀`'s
bond profile is used.

- **`VUMPS`** — variational uniform MPS (Zaletel–Pollmann /
  Vanderstraeten et al.). Each iteration runs the MPSKit template:
  `localupdate_step!` (solve the `AC`/`C` smallest-eigenpair problems site by
  site, `regauge!` to candidate `AL`s), `gauge_step!` (`gaugefix!` restores
  the global right gauge), `envs_step!` (recompute the environments), then
  the `finalize` callback. The convergence criterion is the Galerkin
  residual `calc_galerkin(ψ, H, envs) ≤ alg.tol`.
- **`IDMRG`** — single-site infinite DMRG. Each iteration is a forward
  sweep (solve `AC_hamiltonian` per site, split with `leftorth`, push the
  left environments incrementally) followed by a backward sweep (split with
  `rightorth`, push the right environments). Convergence is
  `ϵ = ‖C[0] − C_old‖`; the state is rebuilt from `AR` afterwards.

Both return `(ψ, envs, ϵ)` with `ϵ` the final convergence measure.

## Time evolution

### TDVP

```julia
timestep(ψ, H, dt, alg::TDVP = TDVP(),
         envs = DMRGCache(ψ, H)) -> (ψ, envs)

time_evolve(ψ₀, H, t_span, alg::TDVP = TDVP(),
            envs = DMRGCache(ψ₀, H); observer = nothing)
    -> (ψ, envs, history)
```

Single-site TDVP (Haegeman et al.): every `AC` and `C` is evolved
independently with the local exponentiate (`alg.integrator`, a KrylovKit
solver), then re-canonicalized pairwise and rebuilt with a global
`gaugefix!`. `dt` is the exponent coefficient itself: real-time evolution
passes `dt = -im·t` (e.g. `t_span = (-im) .* (0:0.01:1)`), imaginary-time
cooling passes `dt = -τ` (e.g. `t_span = -(0:0.05:20)`). `observer(ψ, iter, t)`
collects data at each step; `history` stores the collected values (or the
energy when no observer is given); the iteration log is controlled by
`alg.verbosity`.

### TEBD gates

```julia
apply!(g::AbstractGate{1}, ψ; trunc = alg_orth_trunc(),
       canonicalize = !g.isunitary) -> ψ
apply!(g::AbstractGate{2}, ψ; trunc = alg_orth_trunc(),
       canonicalize = !g.isunitary) -> ψ
swap!(ψ, i; trunc = alg_orth_trunc()) -> ψ
```

Both single-site (`AbstractGate{1}`) and two-site (`AbstractGate{2}`) gates
are supported; the gate type is FMA's unified [`Gate`](@ref) and its
`g.isunitary` field holds the unitarity flag (FMA removed the exported
`isunitary(g)` function). A single-site gate acts on the center tensor
`AC[i]` only: the bond spectra `C[i-1]`, `C[i]` are kept (unitary gates do not
change the Schmidt values) and `AL[i]`/`AR[i]` are recomputed from the
canonical identities with a `regauge!` gauge conversion.
Two-site gates use the Hastings update (aligned with TEMPO/GTEMPO): a single
SVD of the post-gate window distributes the factors onto `AL[i]`, `AR[i+1]`,
`C[i]` without ever dividing the spectrum, so the physical state is preserved
exactly when no truncation is applied.
The support must satisfy `1 <= i <= L` and `j - i < L` (`j = L + 1` is the
wrapping bond `(L, 1)`); non-adjacent gate sites are moved together with
exact unitary swaps.
General (non-unitary) gates break the exact orthogonality of the update, so
`canonicalize` defaults to `!g.isunitary`: non-unitary gates re-canonicalize
with `truncate!` afterwards (pass `canonicalize = false` to skip it).
No initialization is needed: on any mixed-canonical input the canonical
identity network is preserved at machine precision, for single gates and
for gate sequences alike.

## Iterative MPO algebra

The algebra drivers compute `y ≈ W·x` where `x` is an MPS (operator
application) or an MPO (operator composition), with **compute-on-the-fly**
compression: the naive target family is never materialized, and intermediate
memory stays at the single-site level. The algorithm object is positional:
[`VOMPS`](@ref) (overlap-maximizing ALS sweeps, all sites updated against the
same environments) or [`IDMRG`](@ref) (sequential Gauss–Seidel sweeps with
on-the-fly environment transfer and center-matrix-drift convergence — strictly
mirroring MPSKit's `approximate` algorithms); both share the same fixed point.

```julia
mult(W, ψ, alg::CompressionAlgorithm) -> y::CanonicalIMPS
mult(W, W2, alg::CompressionAlgorithm) -> y::CanonicalIMPO
hadamard(ψ1, ψ2, alg::CompressionAlgorithm) -> y::CanonicalIMPS
compress(x, alg::CompressionAlgorithm) -> y
```

- The target bond dimension is carried by the algorithm object: `alg.D`
  (required, `Int`) variationally compresses to bond dimension `D`;
  `IDMRG2` replaces it with a truncation scheme `alg.trunc`（`truncdim(D)`
  等；初猜键维从方案提取）.
- The initial guess is the deterministic `svdguess_*` (bond-wise SVD
  truncation of the naive target); the in-place twins below replace it with
  the user-provided guess.
- In-place twins `mult!(out, W, x, alg)`, `hadamard!(out, ψ1, ψ2, alg)`,
  `compress!(out, x, alg)` write the result back into a user-provided `out`:
  the target bond dimension is taken from the bond profile of
  `out`, and `alg.D`/`alg.trunc` is ignored.
- The strict (compression-free) constructions are the typed operators
  `Base.:*(::NonCanonicalIMPO, ::NonCanonicalIMPO)` / `Base.:*(::NonCanonicalIMPO, ::NonCanonicalIMPS)` /
  `hadamard(::NonCanonicalIMPS, ::NonCanonicalIMPS)` (see `states/linalg.jl` and
  `operators/linalg.jl`) plus the two-argument canonical form `mult(W, ψ)`
  （mpo·mpo 组合的规范代表即 `CanonicalIMPO(W1 * W2)`）; the strict operators
  do not accept `CanonicalIMPS`/`CanonicalIMPO` (convert explicitly first).
- The debug twins `naive_mult` / `naive_hadamard` were removed: the strict
  typed operators (`Base.:*` / `hadamard` on `NonCanonicalIMPO`/`NonCanonicalIMPS`) followed
  by `compress` / `compress!` express the same pipeline.
- All three engines share the same variational fixed point; convergence is
  judged by the Galerkin residual (`VOMPS`) or the bond-0 center-matrix drift
  (`IDMRG`/`IDMRG2`, mirroring MPSKit; `IDMRG2` sweeps update `C[N] ≡ C[0]`
  through the edge windows each pass, keeping the drift well defined).

Applying a time-evolution MPO is `ψ′ = mult(timeevompo(H, -im * dt, WII()), ψ)`.

## Time-evolution MPOs (W^I / W^II / TaylorCluster)

```julia
timeevompo(H, δ, alg::Union{WI,WII,TaylorCluster}) -> W ≈ exp(δ·H)
```

Long-range time-evolution MPOs after Zaletel et al. (PRB 107, 035121
(2023)) — the `WII` block-exponential scheme — and the `N`-th order Taylor
cluster expansion (Van Damme et al., SciPost Phys. 17, 135 (2024)) —
`TaylorCluster(; N, extension, compression)`. Both built on the
Schur-structured `SparseIMPO` layer — the `SparseIMPO` methods of
FiniteMPSAlgorithms' `timeevompo`. `δ` is the exponent coefficient
itself——实时演化 `δ = -im·t`（`exp(-i·H·t)`）、虚时冷却 `δ = -τ`
（`exp(-H·τ)`），同 TDVP 局部指数演化 `integrate` 的约定
（`InfiniteMPSAlgorithms.integrate`，不导出）.

## Sparse MPO layer

`SparseIMPO` stores MPO tensors in Schur (upper-triangular block) form
(level structure `isidentitylevel` / `isemptylevel` — accessible as
`InfiniteMPSAlgorithms.isidentitylevel` etc.; per-side level counts
`space_l` / `space_r`), used by the Hamiltonian
environments (per-level solves) and the time-evolution MPO construction.
Densify with `NonCanonicalIMPO(W)`; inspect per-level dense tensors with
`tompotensor`.

## Observables

```julia
expectationvalue(ψ, H)              # total over the unit cell (N = length(ψ))
expectationvalue(ψ, (1,) => O)      # local one-site value
expectationvalue(ψ, (1, 2) => O12)  # local two-site value
correlator(ψ, O1, O2, i, js)        # ⟨O1(i) O2(j)⟩ for j ∈ js
entropy(ψ, loc; α = 1)              # von Neumann (α = 1) / Rényi entropy
entanglement_spectrum(ψ, loc)
```

`expectationvalue(ψ, H)` / `length(ψ)` is the energy density.

## Models

模型构造器与公共算符（`σx`/`σz`/`Sx` 等）收在 `Models` 子模块：
`using InfiniteMPSAlgorithms.Models` 后直接可用。

```julia
tfim_hamiltonian(; J, h, T)     # SparseIMPO Hamiltonian
heisenberg_xxz(; J, Δ, h, T)
fermi_hubbard(; t, U, μ, T)
```

Each model builder returns a ready-to-use Schur `SparseIMPO`; the `tfim`
family also returns the dense `NonCanonicalIMPO`, the `bulk` SchurMPOTensor, and
the `hamiltonian` in one named tuple.

## Environment caches

- `DMRGCache(ψ, H)` — Hamiltonian-channel environments for the ground-state
  and TDVP drivers (Schur per-level solves for `SparseIMPO`, transfer-matrix
  dominant eigenvectors for `NonCanonicalIMPO`).
- `MultCache(below, operator, above)` / `OverlapCache(below, above)` — the
  ternary application/overlap channels of the algebra engines.
- `recalculate!(envs, ψ, H; kwargs...)` recomputes environments with warm
  starts; the drivers call it automatically with dynamic tolerances.

# ---------------- NonCanonicalIMPO strict algebra (compression-free `*`) ----------------
#
# 严格（无压缩、无规范化的）NonCanonicalIMPO 代数运算，直接重载 `Base.*`。这些运算
# 只支持 `NonCanonicalIMPO`/`NonCanonicalIMPS`——`CanonicalIMPO`/`CanonicalIMPS` 不参与分派
# （需要时显式转换：`CanonicalIMPO(collect(W.Ws))`、
# `CanonicalIMPS(collect(ψ.As))`）。

"""
    _mult_site(W, AL) -> Array{T,3}

Per-site fusion of an MPO tensor with a left-orthogonal MPS tensor:
`B[(wl·bl), u, (wr·br)] = Σ_d W[wl, u, wr, d] · AL[bl, d, br]`（内部工具：
严格 `W * ψ` 的站点融合核，命名空间私有——不导出）。
"""
function _mult_site(W::AbstractArray{T,4}, AL::AbstractArray{U,3}) where {T,U}
    wl, u, wr, _ = size(W)
    bl, _, br = size(AL)
    @tensor B5[wl, bl, u, wr, br] := W[wl, u, wr, d] * AL[bl, d, br]
    return reshape(B5, wl * bl, u, wr * br)
end

"""
    _naive_mul_tensor(W1, W2) -> W12

Rank-4 bond fusion (MPO multiplication kernel, mirroring MPSKit's
`fuse_mul_mpo`): the middle physical index `m` = W1's d = W2's u, and the bond
dimension = product of the two bond dimensions (they need not be equal):

```julia
W12[(wl1, wl2), u, (wr1, wr2), d] = Σ_m W1[wl1, u, wr1, m] · W2[wl2, m, wr2, d]
```
"""
function _naive_mul_tensor(W1::AbstractArray{T,4}, W2::AbstractArray{U,4}) where {T,U}
    size(W1, 4) == size(W2, 2) ||
        throw(DimensionMismatch("MPO multiplication requires W1's physical in (d) to match W2's physical out (u)"))
    # this package's TensorOperations version does not support tuple composite
    # indices; use a flat intermediate tensor + reshape (as in _mult_site)
    @tensor W6[wl1, wl2, u, wr1, wr2, d] :=
        W1[wl1, u, wr1, m] * W2[wl2, m, wr2, d]
    return reshape(W6, size(W1, 1) * size(W2, 1), size(W1, 2),
                   size(W1, 3) * size(W2, 3), size(W2, 4))
end

"""
    Base.:*(W::NonCanonicalIMPO, W2::NonCanonicalIMPO) -> NonCanonicalIMPO
    Base.:*(W::NonCanonicalIMPO, ψ::NonCanonicalIMPS) -> NonCanonicalIMPS

Strict (compression-free) MPO composition / application — the naive exact
construction as a typed operator, mirroring MPSKit's naive `*`:
`NonCanonicalIMPO * NonCanonicalIMPO` composes with kernel
[`_naive_mul_tensor`](@ref) (bond dimension = product of the two bond
dimensions), `NonCanonicalIMPO * NonCanonicalIMPS` applies with kernel
[`_mult_site`](@ref) (bond dimension = W bond × ψ bond). The `*` output unit-cell
length is the **least common multiple** of the two inputs（单胞不同时逐周期
平铺收缩）; per-site physical dimensions must agree. No canonicalization or
normalization is performed — the raw fused tensor string is returned
(`NonCanonicalIMPO`/`NonCanonicalIMPS`). For the canonicalized representative use
`CanonicalIMPO(W * W2)` / `CanonicalIMPS(collect(W * ψ))`; for the variational
compression use `mult(W, ψ, alg)` / `mult(W, W2, alg)`.
"""
function Base.:*(W::NonCanonicalIMPO, W2::NonCanonicalIMPO)
    (length(W2) % length(W) == 0) ||
        throw(DimensionMismatch("incompatible MPO unit-cell lengths"))
    return NonCanonicalIMPO([_naive_mul_tensor(W[_mod1(ℓ, length(W))], W2[ℓ])
                      for ℓ in 1:length(W2)])
end

function Base.:*(W::NonCanonicalIMPO, ψ::NonCanonicalIMPS)
    L, N = length(W), length(ψ)
    P = lcm(L, N)
    all(size(W[_mod1(ℓ, L)], 4) == size(ψ[_mod1(ℓ, N)], 2) for ℓ in 1:P) ||
        throw(DimensionMismatch("incompatible per-site physical dimensions of MPS and MPO"))
    return NonCanonicalIMPS([_mult_site(W[_mod1(ℓ, L)], ψ[_mod1(ℓ, N)]) for ℓ in 1:P])
end

# ---------------- 标量代数 ----------------

# MPSKit convention (scale!(first(mpo), α)): scalar multiplication scales only
# the first tensor; scaling every tensor would change the operator value to
# α^N·W (N = unit-cell length) and would break the minus sign for even N.
function Base.:*(α::Number, W::NonCanonicalIMPO)
    out = [copy(w) for w in W.Ws]
    out[1] = α .* out[1]
    return NonCanonicalIMPO(out)
end
Base.:*(W::NonCanonicalIMPO, α::Number) = α * W
Base.:/(W::NonCanonicalIMPO, α::Number) = (1 / α) * W
Base.:-(W::NonCanonicalIMPO) = (-one(scalartype(W))) * W

# ---------------- Dense ↔ Canonical 转换与 Dense 视图（vectorize/devectorize/superoperator） ----------------

"""
    CanonicalIMPO(W::NonCanonicalIMPO; kwargs...) -> CanonicalIMPO

Mixed-canonicalize a plain MPO（等价于 `CanonicalIMPO(W.Ws; kwargs...)`）。
"""
CanonicalIMPO(W::NonCanonicalIMPO; kwargs...) = CanonicalIMPO(W.Ws; kwargs...)

"""
    noncanonical(W::CanonicalIMPO) -> NonCanonicalIMPO

Convert back to a plain MPO using the left-canonical tensor string `W.AL`.
`tr(∏AL)` is the operator amplitude invariant under gauge transformations
(including phases) (= the construction input amplitude / a positive real λ),
whereas `tr(∏AC)` is C-matrix weighted and gauge dependent; `AL` is used here
to keep the conversion unique.
"""
noncanonical(W::CanonicalIMPO) = NonCanonicalIMPO(collect(W.AL))

"`vectorize(W::NonCanonicalIMPO) -> NonCanonicalIMPS`：[`vectorize`](@ref) 的未规范化副本
（纯融合视图，与 `CanonicalIMPO` 输入的规范携带版共用同一融合约定）。"
vectorize(W::NonCanonicalIMPO) = NonCanonicalIMPS(vectorize(W.Ws))
vectorize(W::SparseIMPO) = vectorize(NonCanonicalIMPO(W))

"`devectorize(ψ::NonCanonicalIMPS) -> NonCanonicalIMPO`：[`devectorize`](@ref) 的未规范化
副本（纯拆分，各站融合物理维须为完全平方数，`r` 可逐站不同）。"
function devectorize(ψ::NonCanonicalIMPS)
    return NonCanonicalIMPO(devectorize(collect(ψ.As)))
end

# ---------------- 算子距离（vectorize 转移矩阵语义） ----------------

"""
    distance2(W₁::NonCanonicalIMPO, W₂::NonCanonicalIMPO) -> Real
    distance(W₁::NonCanonicalIMPO, W₂::NonCanonicalIMPO) -> Real

Operator distance of two MPOs, computed as the `distance` of the
[`vectorize`](@ref)d MPS views（HS 内积 `⟨W₁, W₂⟩ = dot(vectorize(W₁),
vectorize(W₂))`，转移矩阵主导本征值的单胞强度语义，同 `NonCanonicalIMPS` 版本，
见 `src/states/linalg.jl`）：

`‖W₁ − W₂‖² = ‖W₁‖² + ‖W₂‖² − 2·Re⟨W₁, W₂⟩_HS`; `distance = sqrt(distance2)`.

Gauge-invariant but **not** invariant under overall phase/scale —— 严格判
"同一算符、同一整体尺度"用这个；允许整体复比例（射线/共线）语义用
[`fidelity`](@ref)/[`infidelity`](@ref)（`CanonicalIMPO` 版本）。注意 Gram 形式
的浮点消去使两者机器精度一致时距离有 √ε ≈ 1e-8 量级的地板（对比阈值需相应
放宽，而非 1e-12 级）；`kwargs` 透传 `dot`（如 `krylovdim`）.

Extends the `distance`/`distance2` imported from FiniteMPSAlgorithms（`import`
集中在主文件）——与 `NonCanonicalIMPS` 方法在同一函数对象上。
"""
distance2(W₁::NonCanonicalIMPO, W₂::NonCanonicalIMPO; kwargs...) =
    distance2(vectorize(W₁), vectorize(W₂); kwargs...)
distance(W₁::NonCanonicalIMPO, W₂::NonCanonicalIMPO; kwargs...) =
    sqrt(distance2(W₁, W₂; kwargs...))

"""
    fidelity(W₁::NonCanonicalIMPO, W₂::NonCanonicalIMPO) -> Real
    infidelity(W₁::NonCanonicalIMPO, W₂::NonCanonicalIMPO) -> Real

Hilbert–Schmidt fidelity of two plain MPOs, as the [`fidelity`](@ref) of the
[`vectorize`](@ref)d MPS views: `|⟨W₁, W₂⟩_HS| / (‖W₁‖·‖W₂‖) ∈ [0, 1]`
（转移矩阵主导本征值的单胞强度语义，同 `NonCanonicalIMPS` 版本）. Invariant under
gauge, overall phases and scalings —— 射线（共线）语义：变分不动点输出（归一化
自由原则上存在）的一致性用这个，严格判"同一算符、同一整体尺度"用
[`distance`](@ref)（两者互补，`CanonicalIMPO` 的 fidelity 版本见
`src/states/canonicalmpo.jl`）; `kwargs` 透传 `dot`（如 `krylovdim`）.
"""
fidelity(W₁::NonCanonicalIMPO, W₂::NonCanonicalIMPO; kwargs...) =
    fidelity(vectorize(W₁), vectorize(W₂); kwargs...)
infidelity(W₁::NonCanonicalIMPO, W₂::NonCanonicalIMPO; kwargs...) =
    1 - fidelity(W₁, W₂; kwargs...)

"""
    superoperator(W; side = :left) -> NonCanonicalIMPO

The left/right multiplication superoperator of an MPO, as an MPO on the
doubled (bra ⊗ ket) space with the fused index convention of
[`vectorize`](@ref) (`f = u + du·(d - 1)`, `u` the bra / row leg fast):

- `side = :left` (`= superoperator(W, identityimpo(dus))`): `𝓦[bl, f', br, f] = W[bl, u', br, u]·δ[d', d]`,
  so that `𝓦 · vec(X)` is `vec(W·X)` (W multiplies from the left);
- `side = :right` (`= superoperator(identityimpo(dus), transpose(W))`): `𝓦[bl, f', br, f] = δ[u', u]·W[bl, d, br, d']`,
  so that `𝓦 · vec(X)` is `vec(X·W)` (W multiplies from the right).

The bond dimensions are unchanged (the spectator channel carries trivial
δ-bonds) and the physical dimension becomes `du·dd` (square operators only).
The output is a plain `NonCanonicalIMPO` (not canonical). Combined with
[`vectorize`](@ref) this turns operator–operator products into operator–state
problems, e.g. for `mult`:

    mult(superoperator(W1; side = :left),  vectorize(W2)) == vectorize(W1 * W2)
    mult(superoperator(W2; side = :right), vectorize(W1)) == vectorize(W1 * W2)

A typical finite-T purification generator is the sum of the two channel
superoperators, `𝓦_L(H) + 𝓦_R(H)` (= `H ⊗ I + I ⊗ Hᵀ`).
"""
function superoperator(W::NonCanonicalIMPO; side::Symbol = :left)
    dus = phydims(W)
    for ℓ in 1:length(W)
        size(W[ℓ], 4) == dus[ℓ] ||
            throw(ArgumentError("superoperator requires square operators (u == d) at site $ℓ"))
    end
    I = identityimpo(scalartype(W), dus)
    side === :left && return superoperator(W, I)
    side === :right && return superoperator(I, transpose(W))
    throw(ArgumentError("side must be :left or :right, got $side"))
end
superoperator(W::SparseIMPO; side::Symbol = :left) = superoperator(NonCanonicalIMPO(W); side)
superoperator(W::CanonicalIMPO; side::Symbol = :left) = superoperator(noncanonical(W); side)

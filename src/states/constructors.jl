# ---------------- MPS constructors ----------------

"""
    randomimps([T=Float64,] phydims; D, rng=Random.default_rng(), kwargs...) -> CanonicalIMPS
    randomimps([T=Float64,] L; d=2, D, rng=Random.default_rng(), kwargs...) -> CanonicalIMPS

Random MPS with uniform bond dimension `D`, canonicalized into the mixed
canonical form upon construction (`kwargs` 透传末端的
`CanonicalIMPS(As; kwargs...)` → `gaugefix!`，如 `tol`/`maxiter`).
`phydims` gives the per-site physical dimensions (or a uniform `d` over `L`
sites). **`D` 必须由用户显式给出**（无默认值）。
"""
function randomimps(::Type{T}, phydims::AbstractVector{Int}; D::Int,
                    rng::AbstractRNG = Random.default_rng(), kwargs...) where {T<:Number}
    N = length(phydims)
    (N >= 1) || throw(ArgumentError("at least one site is required"))
    As = Vector{Array{T,3}}(undef, N)
    for ℓ in 1:N
        As[ℓ] = randn(rng, T, D, phydims[ℓ], D)
    end
    return CanonicalIMPS(As; kwargs...)
end
randomimps(phydims::AbstractVector{Int}; kwargs...) = randomimps(Float64, phydims; kwargs...)
randomimps(::Type{T}, L::Integer; d::Int = 2, kwargs...) where {T<:Number} =
    randomimps(T, fill(d, L); kwargs...)
randomimps(L::Integer; kwargs...) = randomimps(Float64, L; kwargs...)

"""
    prodimps([T=Float64,] phydims, states) -> CanonicalIMPS

Product state with bond dimension 1; `states[ℓ]` gives the basis index at each
site (defaults to all `1`).
"""
function prodimps(::Type{T}, phydims::AbstractVector{Int},
                  states::AbstractVector{Int} = ones(Int, length(phydims))) where {T<:Number}
    N = length(phydims)
    (length(states) == N) || throw(DimensionMismatch("length of states must equal the number of sites"))
    As = Vector{Array{T,3}}(undef, N)
    for ℓ in 1:N
        A = zeros(T, 1, phydims[ℓ], 1)
        A[1, states[ℓ], 1] = one(T)
        As[ℓ] = A
    end
    return CanonicalIMPS(As)
end
prodimps(phydims::AbstractVector{Int}, states::AbstractVector{Int} = ones(Int, length(phydims))) =
    prodimps(Float64, phydims, states)

# ---------------- MPO constructors ----------------

"""
    identityimpo([T=Float64,] phydims) -> NonCanonicalIMPO

Identity MPO: bond dimension 1, `W[1, u, 1, d] = δ(u, d)`.
"""
function identityimpo(::Type{T}, phydims::AbstractVector{Int}) where {T<:Number}
    Ws = Vector{Array{T,4}}(undef, length(phydims))
    for (ℓ, dd) in enumerate(phydims)
        W = zeros(T, 1, dd, 1, dd)
        for s in 1:dd
            W[1, s, 1, s] = one(T)
        end
        Ws[ℓ] = W
    end
    return NonCanonicalIMPO(Ws)
end
identityimpo(phydims::AbstractVector{Int}) = identityimpo(Float64, phydims)

"""
    randomimpo([T=Float64,] phydims; D, rng=Random.default_rng(), kwargs...) -> CanonicalIMPO
    randomimpo([T=Float64,] L; d=2, D, rng=Random.default_rng(), kwargs...) -> CanonicalIMPO

Random MPO with uniform bond dimension `D`, mixed-canonicalized upon
construction（`kwargs` 透传末端的 `CanonicalIMPO(Ws; kwargs...)` → `gaugefix!`，
与 [`randomimps`](@ref) 同款；需要原始未规范化张量串的测试可用
`rand_denseimpo`）。Generically non-Hermitian; for physical models use the
constructors in `models.jl`. `phydims` gives the per-site physical dimensions
(or a uniform `d` over `L` sites).
**`D` 必须由用户显式给出**（无默认值）。
"""
function randomimpo(::Type{T}, phydims::AbstractVector{Int}; D::Int,
                    rng::AbstractRNG = Random.default_rng(), kwargs...) where {T<:Number}
    N = length(phydims)
    Ws = Vector{Array{T,4}}(undef, N)
    for ℓ in 1:N
        Ws[ℓ] = randn(rng, T, D, phydims[ℓ], D, phydims[ℓ])
    end
    return CanonicalIMPO(Ws; kwargs...)
end
randomimpo(phydims::AbstractVector{Int}; kwargs...) = randomimpo(Float64, phydims; kwargs...)
randomimpo(::Type{T}, L::Integer; d::Int = 2, kwargs...) where {T<:Number} =
    randomimpo(T, fill(d, L); kwargs...)
randomimpo(L::Integer; kwargs...) = randomimpo(Float64, L; kwargs...)

# ---------------- changebond! (bond-profile adjustment; reference: FiniteMPSAlgorithms) ----------------

"""
    resize_bonds(A::Union{MPSTensor,MPOTensor}, D::Integer; noise::Real = 0)

把 3 腿（`MPSTensor`）或 4 腿（`MPOTensor`）张量的两条键腿（第 1、3 维）
**一次性** resize 到 `D`（首部子块保留；不足则扩容，超出则截取）——
InfiniteTEMPO 的同名函数（只对这两种张量有定义）。

扩容块以**相对量级** `noise·max|A|` 的随机元填充（`noise = 0` 即零填充，张量
严格不变；缩键时整个输出都是前导子块、不含噪声块）；`noise ≠ 0` 用于打破
扩容后的键退化：零填充得到秩亏的态（奇异值含一批精确零），规范不被唯一确定，
单点 TDVP/VUMPS 等依赖规范的算法会给出表示依赖的结果。相对量级与张量自身
尺度无关，比绝对量级 `noise·randn` 更稳健。两键已等于 `D` 时直接返回原数组。
"""
function resize_bonds(A::Union{AbstractArray{T,3},AbstractArray{T,4}}, D::Integer;
                      noise::Real = 0) where {T}
    s1, s2, s3 = size(A, 1), size(A, 2), size(A, 3)
    tail = ntuple(i -> size(A, i), ndims(A))[4:end]
    (s1 == D && s3 == D) && return A
    amp = noise * maximum(abs, A)
    sz = (D, s2, D, tail...)
    B = iszero(amp) ? zeros(T, sz) : amp .* randn(T, sz)
    # 双边前导子块赋值（缩键时源小于 B、扩键时 A 全量落入——InfiniteTEMPO 原版
    # `B[...] .= A` 在缩键场景广播源大于目标会 DimensionMismatch，此处修正）
    r = ntuple(i -> 1:min(size(A, i), size(B, i)), ndims(A))
    B[r...] .= A[r...]
    return B
end

"""
    changebond!(ψ::CanonicalIMPS; D::Int, noise::Real = 1e-10, kwargs...) -> ψ

把每个 site tensor 的键维**强制**改到 `D`（每个 bond 都是 `D`；参考
FiniteMPSAlgorithms 的同名函数）：`AL` 串逐站经 [`resize_bonds`](@ref)
调到 `D`（不足则扩容、超出则截取前导子块），随后用 [`CanonicalIMPS`](@ref)
重新包装，恢复混合规范。各 bond 已等于 `D` 时直接返回、不做任何改动。
用于构造迭代压缩（`mult!` / `compress!`）的初猜。

`kwargs` 透传给重新包装的 [`CanonicalIMPS`](@ref) 构造器（即 `gaugefix!` 的
keyword，如 `tol` / `maxiter`）。

注意：**infinite MPS 的键维不受物理维乘积限制**（`D` 可以任意大，周期链上每个
bond 都能取到 `D`），因此这里忠实按用户给的 `D`，不做 `min(D, ∏d)` 之类的截断；
这与有限链"最大键维 = 切开一侧的物理维乘积"不同。

`noise` 填充扩容出的新块（`0` 即零填充，态严格不变）：零填充得到秩亏的态
（`C` 的奇异值含一批精确零），规范不被唯一确定，单点 TDVP/VUMPS 等依赖规范的
算法会因此给出表示依赖的结果（FiniteMPSAlgorithms 的 `TDVP1` docstring 记录了
同一现象）；默认 `1e-10` 足以打破退化。
"""
function changebond!(ψ::CanonicalIMPS; D::Int, noise::Real = 1e-10, kwargs...)
    N = length(ψ)
    # 各 bond 已等于 D ⇒ 无需改动，提前返回
    all(bonddim(ψ, ℓ) == D for ℓ in 1:N) && return ψ
    for ℓ in 1:N
        ψ.AL[ℓ] = resize_bonds(ψ.AL[ℓ], D; noise = noise)
    end
    y = CanonicalIMPS(collect(ψ.AL); kwargs...)
    copy!(ψ.AL, y.AL)
    copy!(ψ.AR, y.AR)
    copy!(ψ.C, y.C)
    copy!(ψ.AC, y.AC)
    return ψ
end

"""
    changebond!(ψ::NonCanonicalIMPS; D::Int, noise::Real = 1e-10) -> ψ

[`changebond!`](@ref) 的 Dense 版：`As` 张量串逐站经 [`resize_bonds`](@ref)
调到 `D`（不足则扩容、超出则截取前导子块）。Dense 家族不
携带规范数据，无需重新包装——键 profile 调整即全部工作。各 bond 已等于 `D`
时直接返回、不做任何改动。

`noise` 语义同 [`CanonicalIMPS`](@ref) 版（`0` 即零填充，张量串严格不变）。
"""
function changebond!(ψ::NonCanonicalIMPS; D::Int, noise::Real = 1e-10)
    all(bonddim(ψ, ℓ) == D for ℓ in 1:length(ψ)) && return ψ
    for ℓ in 1:length(ψ)
        ψ.As[ℓ] = resize_bonds(ψ.As[ℓ], D; noise = noise)
    end
    return ψ
end

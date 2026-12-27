# ---- 周期 trace 表示的稠密辅助（algebra 与 api 共用）----

# ---- TEBD 门的 Pair{Int,Int} 矩阵便捷构造（仅测试用；包内已移除该形式）----
# 注意不能用与类型同名的函数定义（`function Gate(...)` 会在 Main 里创建
# 新函数**遮蔽 using 进来的类型绑定**，NTuple 构造随之 MethodError），故 helper
# 取独立名。`d²×d²` 矩阵按 Kronecker 约定 `(i1 i2)', (i1 i2)`（site i1 为慢
# 指标），column-major reshape 得 (i2', i1', i2, i1)，permute 到张量约定
# (i1', i2', i1, i2) 后委托 FMA 的 Gate NTuple 构造（rank/positions-distinct
# 检查随之生效、support 内部排序；unitarity 由构造器按 atol 自动检测并存于
# `g.isunitary` 字段；两侧物理维需相同）。
function pair_gate(positions::Pair{Int, Int}, op::AbstractMatrix)
    d2 = size(op, 1)
    d = isqrt(d2)
    d^2 == d2 || throw(ArgumentError("operator dimension must be a perfect square"))
    positions.first < positions.second || throw(ArgumentError("positions must be ascending"))
    t = permutedims(reshape(Matrix{scalartype(op)}(op), d, d, d, d), (2, 1, 4, 3))
    return Gate((positions.first, positions.second), t)
end

"""
    shift_local_energies(H::SparseIMPO, λs) -> SparseIMPO

逐 site 加 `λᵢ·I`（对标 MPSKit 的 `H + λs`，仅测试用）：直接注入各站 Schur
张量的 `D` 角（on-site 项）——能量平移不引入新通道，键维保持不变；逐站取
物理维（unit cell 内各站物理维允许不同）。
"""
function shift_local_energies(H::SparseIMPO, λs::AbstractVector{<:Number})
    (length(H) == length(λs)) || throw(DimensionMismatch("unit-cell lengths do not match"))
    Ws = Vector{SchurMPOTensor{scalartype(H)}}(undef, length(H))
    for i in 1:length(H)
        W = copy(H[i])
        W.D .+= λs[i] * one(W.D)
        Ws[i] = W
    end
    return SparseIMPO(PeriodicVector(Ws))
end

# MPS：c[(s1…sN)] = tr(∏ AL[ℓ][:, s_ℓ, :])（左规范张量的周期 trace）。
# 注意必须用 AL 而非 AC：混合规范下 AC = AL·C 在张量间插入 C 矩阵，
# tr(∏AC) 是规范依赖的 C 加权量；而 tr(∏AL) = tr(∏A_raw)/λ（λ 实正），
# 是构造器确定性产出、规范变换（含相位）下不变的射线幅值。
function _dense_trace(ALs)
    N = length(ALs)
    dims = Tuple(size(ALs[ℓ], 2) for ℓ in 1:N)
    T = eltype(ALs[1])
    c = zeros(T, dims)
    for idx in CartesianIndices(dims)
        s = Tuple(idx)
        M = Matrix{T}(I, size(ALs[1], 1), size(ALs[1], 1))
        for ℓ in 1:N
            M = M * ALs[ℓ][:, s[ℓ], :]
        end
        c[idx] = tr(M)
    end
    return c
end

_dense_mps_repr(ψ) = _dense_trace(collect(ψ.AL))
_dense_mps_repr(ψ::NonCanonicalIMPS) = _dense_trace(collect(ψ))

# MPO：O[(u1…uN), (d1…dN)] = tr(∏ W[ℓ][:, u_ℓ, :, d_ℓ])
function _dense_mpo_repr(W)
    N = length(W)
    dus = Tuple(size(W[ℓ], 2) for ℓ in 1:N)
    dds = Tuple(size(W[ℓ], 4) for ℓ in 1:N)
    T = eltype(W[1])
    O = zeros(T, dus..., dds...)
    for uidx in CartesianIndices(dus), didx in CartesianIndices(dds)
        u, d = Tuple(uidx), Tuple(didx)
        M = Matrix{T}(I, size(W[1], 1), size(W[1], 1))
        for ℓ in 1:N
            M = M * W[ℓ][:, u[ℓ], :, d[ℓ]]
        end
        O[uidx, didx] = tr(M)
    end
    return O
end

"""
    rand_denseimpo([T=Float64,] phydims; D, rng=Random.default_rng()) -> NonCanonicalIMPO

原始（未规范化、未定规范）NonCanonicalIMPO 随机 fixture：`randomimpo` 返回
`CanonicalIMPO`（构造即混合规范），需要原始张量串的测试（严格 `*` / `⊙`、
dense-vs-canonical 对照、稠密表示索引访问）用此构造。
"""
rand_denseimpo(::Type{T}, phydims::AbstractVector{Int}; D::Int,
               rng::AbstractRNG = Random.default_rng()) where {T<:Number} =
    NonCanonicalIMPO([randn(rng, T, D, phydims[ℓ], D, phydims[ℓ]) for ℓ in eachindex(phydims)])
rand_denseimpo(phydims::AbstractVector{Int}; kwargs...) =
    rand_denseimpo(Float64, phydims; kwargs...)

# ---- 非均匀键 profile 的辅助（unit cell > 1 且各 bond 键维不同）----

"在维度 `dim` 的尾部插入 `m` 维零块。"
_zextdim(A::AbstractArray{T}, m::Int, dim::Int) where {T} =
    cat(A, zeros(T, ntuple(i -> i == dim ? m : size(A, i), ndims(A))...); dims = dim)

"把 Q 的列从 χ 补全到 χ+n（新列与旧列正交归一）。"
function _coldone(Q::AbstractMatrix, n::Int)
    Y = randn(eltype(Q), size(Q, 1), n)
    return hcat(Q, Matrix(qr(Y - Q * (Q' * Y)).Q))
end

"把 R 的行从 χ 补全到 χ+n（新行与旧行正交归一）。"
function _rowdone(R::AbstractMatrix, n::Int)
    Y = randn(eltype(R), size(R, 2), n)
    return vcat(R, Matrix(qr(Y - R' * (R * Y)).Q)')
end

"""
键 profile `χ`（各 bond 的键维）的最小非均匀混合规范态：随机左等距 AL 串 +
`C₀ = I_{χ[N]}`，交给 `CanonicalIMPS(ALs, C₀)` 求右规范形式。
"""
function _nonuniform_mps(χ::Vector{Int}, d::Int; T::Type = ComplexF64)
    N = length(χ)
    ALs = Vector{Array{T,3}}(undef, N)
    for ℓ in 1:N
        χl = χ[mod1(ℓ - 1, N)]
        Q, _ = qr(randn(T, χl * d, χ[ℓ]))
        ALs[ℓ] = reshape(Matrix(Q)[:, 1:χ[ℓ]], χl, d, χ[ℓ])
    end
    return CanonicalIMPS(ALs, Matrix{T}(I, χ[N], χ[N]))
end

"""
把 MPS 第 `ℓ` 条 bond 的键维从 χ 零填充放大到 χ+n：**同一物理态**（新增的
Schmidt 方向权重为零），AL/AR 保持等距（新列/新行取正交归一补全），新指标一律
追加在末尾。可用于检验非均匀键下所有观测量必须与填充前逐一相等。
"""
function _padbond!(ψ::CanonicalIMPS, ℓ::Int, n::Int)
    N = length(ψ)
    ℓn = mod1(ℓ + 1, N)
    χ = size(ψ.C[ℓ], 1)
    dl, d, _ = size(ψ.AL[ℓ])
    ψ.AL[ℓ] = reshape(_coldone(reshape(ψ.AL[ℓ], dl * d, χ), n), dl, d, χ + n)
    ψ.AR[ℓ] = _zextdim(ψ.AR[ℓ], n, 3)
    ψ.AL[ℓn] = _zextdim(ψ.AL[ℓn], n, 1)
    dl2, d2, dr2 = size(ψ.AR[ℓn])
    ψ.AR[ℓn] = reshape(_rowdone(reshape(ψ.AR[ℓn], χ, d2 * dr2), n), χ + n, d2, dr2)
    C = zeros(eltype(ψ.C[ℓ]), χ + n, χ + n)
    C[1:χ, 1:χ] = ψ.C[ℓ]
    ψ.C[ℓ] = C
    ψ.AC[ℓ] = _zextdim(ψ.AC[ℓ], n, 3)
    ψ.AC[ℓn] = _zextdim(ψ.AC[ℓn], n, 1)
    return ψ
end

"""
把 `NonCanonicalIMPO` 第 `ℓ` 条 bond 的键维零填充放大到 χ+n：**同一算符**（新增 MPO
通道全零），新指标一律追加在末尾（两侧位置必须一致）。
"""
function _padbond(W::NonCanonicalIMPO, ℓ::Int, n::Int)
    N = length(W)
    ℓn = mod1(ℓ + 1, N)
    Ws = [copy(w) for w in W.Ws]
    Ws[ℓ] = _zextdim(Ws[ℓ], n, 3)
    Ws[ℓn] = _zextdim(Ws[ℓn], n, 1)
    return NonCanonicalIMPO(Ws)
end

"3 站点胞 TFI 的 `SparseIMPO`（unit cell = 3，用于非均匀键的单元胞测试）。"
function _tfim3(; J::Real = 1.0, h::Real = 1.3, T::Type = ComplexF64)
    W = mpohamiltonian(-h * σz(T), [(-J, σx(T), σx(T))])
    return SparseIMPO([W, W, W])
end


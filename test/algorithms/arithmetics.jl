# =====================================================================
# 算术运算测试：严格运算（NonCanonicalIMPO * / ⊙(NonCanonicalIMPS)）+ 迭代压缩 +
# mult!/compress!/hadamard! 的完全对齐
#
# - NonCanonicalIMPO * NonCanonicalIMPO / NonCanonicalIMPO * NonCanonicalIMPS / ⊙(NonCanonicalIMPS)：
#   严格运算（不压缩、不正则化），周期 trace 表示下验证算符乘积 / 波形作用 /
#   逐点乘积结构；
# - copyphyims：NonCanonicalIMPS→NonCanonicalIMPO 的物理腿复制（对齐 FiniteMPSAlgorithms
#   的 copyphydims），⊙ ≡ mult(copyphyims(ψ1), ψ2)；
# - mult! ≡ compress!（同初态+同参数：同迭代数、终态一致）；
# - 变分压缩（D::Int）验证 VOMPS 与 IDMRG 两条算法路径收敛到同一结果；
# - 数值断言基于周期 trace 表示（_dense_mps_repr / _dense_mpo_repr，定义于
#   testhelpers.jl；规范变换下望远相消，是纯规范不变的波形/算符表示）。
# =====================================================================

@testset "严格运算：NonCanonicalIMPO * / ⊙(NonCanonicalIMPS)（debug 基准）" begin
    T = ComplexF64
    Random.seed!(47)
    W1 = rand_denseimpo(T, [2, 2]; D = 2)
    W2 = rand_denseimpo(T, [2, 2]; D = 3)
    ψ1 = randomimps(T, [2, 2]; D = 3)

    # mpo*mpo：键维 = 两键维乘积，稠密算符 = 矩阵乘积，返回原始 NonCanonicalIMPO
    P = W1 * W2
    @test P isa NonCanonicalIMPO && length(P) == 2
    @test size(P[1]) == (6, 2, 6, 2)
    @test reshape(_dense_mpo_repr(P), 4, 4) ≈
          reshape(_dense_mpo_repr(W1), 4, 4) * reshape(_dense_mpo_repr(W2), 4, 4) atol = 1e-10

    # mpo*mps：键维 = W 键维 × ψ 键维，波形 ∝ W·ψ（稠密算符作用在波形上），
    # 返回原始 NonCanonicalIMPS
    Kψ = W1 * NonCanonicalIMPS(collect(ψ1.AL))
    @test Kψ isa NonCanonicalIMPS && length(Kψ) == 2
    @test size(Kψ[1]) == (6, 2, 6)
    cψf = vec(_dense_mps_repr(Kψ))
    M = reshape(_dense_mpo_repr(W1), 4, 4)
    dψ = vec(_dense_mps_repr(ψ1))
    ls = dot(M * dψ, cψf) / dot(cψf, cψf)
    @test norm(M * dψ .- ls .* cψf) / norm(M * dψ) < 1e-10
end

@testset "⊙(NonCanonicalIMPS)：波形逐点乘积（debug 基准）" begin
    T = ComplexF64
    Random.seed!(49)
    ψ1 = randomimps(T, [2, 2]; D = 3)
    ψ2 = randomimps(T, [2, 2]; D = 4)
    K = NonCanonicalIMPS(collect(ψ1.AL)) ⊙ NonCanonicalIMPS(collect(ψ2.AL))
    @test K isa NonCanonicalIMPS
    @test size(K[1]) == (12, 2, 12)   # 物理维不变，键维 = 3·4
    # 原始 zip 张量串的周期 trace 严格逐点：两条虚拟链独立 → trace 因子化
    c1 = _dense_trace(collect(ψ1.AL))
    c2 = _dense_trace(collect(ψ2.AL))
    @test _dense_trace(collect(K)) ≈ c1 .* c2 atol = 1e-10
end

@testset "mult：MPO 乘法（朴素精确对照 + 压缩）" begin
    T = ComplexF64
    Random.seed!(44)
    W1 = rand_denseimpo(T, [2, 2]; D = 2)
    W2 = rand_denseimpo(T, [2, 2]; D = 3)
    I2 = identityimpo(T, [2, 2])
    # 严格乘法 = 稠密算符矩阵乘法，键维 = 两键维乘积
    P = W1 * W2
    @test P isa NonCanonicalIMPO && bonddim(P, 1) == 6
    @test reshape(_dense_mpo_repr(P), 4, 4) ≈
          reshape(_dense_mpo_repr(W1), 4, 4) * reshape(_dense_mpo_repr(W2), 4, 4) atol = 1e-10
    # 迭代乘法：W1·I = W1（D = 2 = 目标键维）。与目标平行即可（整体相位/尺度是
    # 输出射线规范的自由度）
    P1, _, _ = mult(W1, I2, VOMPS(D = 2))
    @test P1 isa CanonicalIMPO && bonddim(P1, 1) == 2
    dP1 = vec(_dense_mpo_repr(noncanonical(P1)))
    dW1v = vec(_dense_mpo_repr(W1))
    ls1 = dot(dP1, dW1v) / dot(dP1, dP1)
    @test norm(dW1v .- ls1 .* dP1) / norm(dW1v) < 1e-8
    # 压缩路径：2·Wa·I（键 2）压到 D=1 精确（秩-1 目标），两算法。
    wa = rand_denseimpo(T, [2, 2]; D = 1)
    dwa = _dense_mpo_repr(wa)
    tgt = 2 .* dwa
    s2 = NonCanonicalIMPO([cat(wa[ℓ], wa[ℓ]; dims = (1, 3)) for ℓ in 1:length(wa)])   # blockdiag(wa, wa)
    for alg in (VOMPS(D = 1, maxiter = 200), IDMRG(D = 1, maxiter = 200))
        Random.seed!(1)
        Pc, _, _ = mult(s2, I2, alg)
        @test bonddim(Pc, 1) == 1
        d = _dense_mpo_repr(noncanonical(Pc))
        ls = dot(vec(d), vec(tgt)) / dot(vec(d), vec(d))
        @test norm(vec(tgt) .- ls .* vec(d)) / norm(vec(tgt)) < 1e-6
    end
    # 变分解结构唯一性：重复运行（独立随机冷启动流）与引擎间直接一致
    # （fidelity ≈ 1；解不依赖冷启动方式，同 compress 结构唯一性 testset）
    Random.seed!(8001)
    P1b, _, _ = mult(W1, I2, VOMPS(D = 2))
    @test fidelity(P1b, P1) > 1 - 1e-6
    Random.seed!(8002)
    P1c, _, _ = mult(W1, I2, IDMRG(D = 2))
    @test fidelity(P1c, P1) > 1 - 1e-6
end

"严格施加（W * ψ 的规范代表；二参数 mult 已删除，等价表达）。构造器的
gaugefix 幂迭代自带归一化（uniform_leftorth! 每轮 normalize!(C)）。"
apply_exact(W, ψ) = CanonicalIMPS((W * NonCanonicalIMPS(collect(ψ.AL))).As)

@testset "mult：结果类型与正则性（含 naive 兜底）" begin
    # 确认点 1：mult 的所有 MPO 输出（精确 / lazy / naive 兜底）一律
    # CanonicalIMPO 且 ismixedcanonical，不得透出 NonCanonicalIMPO
    T = ComplexF64
    Random.seed!(46)
    W1 = rand_denseimpo(T, [2, 2]; D = 2)
    W2 = rand_denseimpo(T, [2, 2]; D = 3)
    I2 = identityimpo(T, [2, 2])
    # 精确（无 alg）：严格 `*` + 构造器规范代表（自带归一化；mult 的两参数
    # mpo·mpo 版本已删除）
    Pe = CanonicalIMPO(W1 * W2)
    @test Pe isa CanonicalIMPO && ismixedcanonical(Pe) && bonddim(Pe, 1) == 6
    # mpo·mps 精确路径
    ψ = randomimps(T, [2, 2]; D = 3)
    y = apply_exact(W1, ψ)
    @test y isa CanonicalIMPS && ismixedcanonical(y)
    # lazy 路径
    Pl, _, _ = mult(W1, I2, VOMPS(D = 2))
    @test Pl isa CanonicalIMPO && ismixedcanonical(Pl)
    # naive 兜底：maxiter = 0 使 lazy 引擎不收敛（overlap 不达 0.9N）而触发兜底
    Pf, _, _ = mult(W1, W2, VOMPS(D = 4, maxiter = 0))
    @test Pf isa CanonicalIMPO && ismixedcanonical(Pf)
    Pf2, _, _ = mult(W1, W2, IDMRG(D = 4, maxiter = 0))
    @test Pf2 isa CanonicalIMPO && ismixedcanonical(Pf2)
end

@testset "mult：实输入 × 复 leading vector（MPSKit 对齐）" begin
    # 确认点 2：MPSKit 的环境张量在复域分配——实输入下 ⟨bra|W|ket⟩ 融合转移
    # 的 leading vector 可为复，环境按 eigsolve 的实际 eltype（复）存放、通道
    # 升为复算术（不取实部、不报错）。本测试构造 bond-1 链（d = 2，A_p = 1/√2）
    # 与 w = 2 的实 MPO，使融合转移 T = 2·[[0,1],[-1,0]]（本征值 ±2i，严格
    # 无实主导本征对）。
    T = Float64
    d = 2
    a = fill(1 / sqrt(2), d)
    ψ = CanonicalIMPS([reshape(a, 1, d, 1)])                # N = 1，键维 1
    M = [0.0 1.0; -1.0 0.0]
    W4 = reshape([M[w2, w1] / 4 for w1 in 1:2, u in 1:d, w2 in 1:2, dd in 1:d], 2, d, 2, d)
    Wo = NonCanonicalIMPO([W4])   # Σ_{u,d} W[w,u,w′,d] = M[w′,w] ⇒ 融合转移 = 2M
    # 前提固化：融合转移主本征值严格非实，eigsolve 返回复向量
    λs, _ = eigsolve(v -> vec(push_env_left(reshape(v, 1, 2, 1), ψ.AL[1], Wo[1], ψ.AL[1])),
                     ones(2), 1, :LM; ishermitian = false)
    @test abs(imag(λs[1])) > 0.9 * abs(λs[1])

    # 精确 mult（naive fuse + gaugefix，实通道）：正则且保持实
    ye = apply_exact(Wo, ψ)
    @test ye isa CanonicalIMPS && ismixedcanonical(ye) && scalartype(ye) == Float64
    # VOMPS / IDMRG：复环境通道下不崩溃；结果提升为复（MPSKit 对齐）、
    # 混合正则恒等式严格成立、范数 1
    for alg in (VOMPS(D = 2, maxiter = 50), IDMRG(D = 2, maxiter = 50))
        yv, _, _ = mult(Wo, ψ, alg)
        @test yv isa CanonicalIMPS && ismixedcanonical(yv)
        @test scalartype(yv) <: Complex
        @test norm(yv) ≈ 1 atol = 1e-10
    end
    # mpo·mpo 兜底（identity 通道，实）：同样正则
    Pf, _, _ = mult(Wo, Wo, VOMPS(D = 2, maxiter = 0))
    @test Pf isa CanonicalIMPO && ismixedcanonical(Pf)
end

@testset "hadamard：element-wise 乘积（物理维不变）" begin
    T = ComplexF64
    Random.seed!(45)
    ψ1 = randomimps(T, [2, 2]; D = 3)
    ψ2 = randomimps(T, [2, 2]; D = 3)
    c1 = _dense_mps_repr(ψ1)
    c2 = _dense_mps_repr(ψ2)

    # 严格路径（NonCanonicalIMPS）：原始 zip 张量串的周期 trace 严格逐点，物理维不变、
    # 键维 = 3·3（严格运算不支持 CanonicalIMPS——需要规范代表时显式转换）
    H12 = NonCanonicalIMPS(collect(ψ1.AL)) ⊙ NonCanonicalIMPS(collect(ψ2.AL))
    @test H12 isa NonCanonicalIMPS
    @test phydims(H12) == [2, 2]
    @test max_bonddim(H12) == 9
    dH = vec(_dense_mps_repr(H12))
    tgt = vec(c1 .* c2)
    ls = real(dot(dH, tgt)) / real(dot(dH, dH))
    @test norm(tgt .- ls .* dH) / norm(tgt) < 1e-10

    # 压缩路径（两算法）：D = 9 = 精确键维 → 无损，与严格乘积的规范代表平行
    H12c = CanonicalIMPS(collect(H12.As))
    for alg in (VOMPS(D = 9, maxiter = 200), IDMRG(D = 9, maxiter = 200))
        Hc, _, _ = hadamard(ψ1, ψ2, alg)
        @test max_bonddim(Hc) == 9
        @test abs(dot(Hc, H12c)) > 1 - 1e-8
    end
    # 变分解结构唯一性：重复运行（独立随机冷启动流）与引擎间直接一致
    Href, _, _ = hadamard(ψ1, ψ2, VOMPS(D = 9, maxiter = 200))
    Random.seed!(8003)
    Hrep, _, _ = hadamard(ψ1, ψ2, VOMPS(D = 9, maxiter = 200))
    @test fidelity(Hrep, Href) > 1 - 1e-6
    Random.seed!(8004)
    Hid, _, _ = hadamard(ψ1, ψ2, IDMRG(D = 9, maxiter = 200))
    @test fidelity(Hid, Href) > 1 - 1e-6

    # 长度不同 ⇒ lcm 单胞（逐周期平铺 zip）；逐 site 物理维不匹配仍抛错
    h23 = NonCanonicalIMPS(collect(ψ1.AL)) ⊙
          NonCanonicalIMPS(collect(randomimps(T, [2, 2, 2]; D = 2).AL))
    @test h23 isa NonCanonicalIMPS && length(h23) == 6        # lcm(2, 3) = 6
    @test_throws DimensionMismatch (NonCanonicalIMPS(collect(ψ1.AL)) ⊙
                                    NonCanonicalIMPS(collect(randomimps(T, [3, 2]; D = 3).AL)))

    # 语义注记：ψ2 = dag(ψ1) 时 c12 ∝ |c1|² 为逐点模方（非负实波形），
    # 而不是密度矩阵；密度矩阵需 u/d 双腿的 MPO 表示（另一类构造）
    Habs = NonCanonicalIMPS(collect(ψ1.AL)) ⊙ NonCanonicalIMPS(collect(dag(ψ1).AL))
    dHabs = vec(_dense_mps_repr(Habs))
    tgtabs = vec(abs2.(c1))
    lsabs = real(dot(dHabs, tgtabs)) / real(dot(dHabs, dHabs))
    @test norm(tgtabs .- lsabs .* dHabs) / norm(tgtabs) < 1e-10
end

@testset "hadamard zip 核：非均匀键（矩形张量）" begin
    # _zip_push_left / _mapAC_zip 的输出腿是因子的**右键**——旧实现误用左键维
    # 分配/reshape，均匀键下恰好恒等（测试抓不到），矩形键下直接形状错。
    # 此处用左右键维不同的张量对照逐物理片 staging 的直接收缩参照固化
    # （@tensor 不支持同一未收缩指标跨两个操作数的 batched 形式，须切片）。
    T = ComplexF64
    Random.seed!(46)
    A1 = randn(T, 3, 2, 4)      # A1[a, s, b]：左键 3、右键 4
    A2 = randn(T, 5, 2, 2)      # A2[c, s, e]：左键 5、右键 2
    below = randn(T, 6, 2, 7)   # below[bl, s, bl′]
    L = randn(T, 6, 3, 5)       # L[bl, a, c]（site 左键侧环境）
    GR = randn(T, 4, 2, 9)      # GR[b, e, xR]（site 右键侧环境）
    GL = randn(T, 8, 3, 5)      # GL[xL, a, c]

    Lp = InfiniteMPSAlgorithms._zip_push_left(L, below, A2, A1)
    Lref = zeros(T, 7, 4, 2)
    for s in 1:2
        bs, A1s, A2s = below[:, s, :], A1[:, s, :], A2[:, s, :]
        Lref .+= @tensor tmp[bl′, b, e] :=
            conj(bs[bl, bl′]) * L[bl, a, c] * A2s[c, e] * A1s[a, b]
    end
    @test size(Lp) == (7, 4, 2)
    @test Lp ≈ Lref atol = 1e-12

    k = InfiniteMPSAlgorithms._mapAC_zip(GL, GR, A2, A1)
    kref = zeros(T, 8, 2, 9)
    for p in 1:2
        A1p, A2p = A1[:, p, :], A2[:, p, :]
        kref[:, p, :] .+= @tensor tmp[xL, xR] :=
            GL[xL, a, c] * A2p[c, e] * A1p[a, b] * GR[b, e, xR]
    end
    @test size(k) == (8, 2, 9)
    @test k ≈ kref atol = 1e-12
end

@testset "非均匀键：compress / mult / hadamard 端到端" begin
    # 键 profile 逐站不同（周期闭合）的链/算符走全部三条变分通道——
    # zip 核的矩形键修复（上一 testset）由此在引擎级固化：旧实现下
    # hadamard 通道直接形状错；其余通道核逐站取维（审计无均匀键假设），
    # 端到端覆盖 VOMPS（环境 fixedpoint 重解路径）与 IDMRG（增量推进路径）。
    T = ComplexF64
    Random.seed!(48)

    # 键 profile [4,2,2]（phys [2,3,2]）；bond ℓ = site ℓ 右键
    ψnu = CanonicalIMPS([randn(T, 2, 2, 4), randn(T, 4, 3, 2), randn(T, 2, 2, 2)])
    # MPO 键 profile [4,2,3]
    Ws = [randn(T, 3, 2, 4, 2), randn(T, 4, 3, 2, 3), randn(T, 2, 2, 3, 2)]
    W = CanonicalIMPO(Ws)
    # mult 的 ket：键 [3,2,2]；乘积键 = (wl·bl, wr·br) = [12,4,6] → D = 12 无损
    As2 = [randn(T, 2, 2, 3), randn(T, 3, 3, 2), randn(T, 2, 2, 2)]
    ψ2nu = CanonicalIMPS(As2)
    # mpo·mpo 因子：键 [3,2,3] / [3,4,4]；乘积键 [12,8,12] → D = 12 无损
    W1s = [randn(T, 3, 2, 3, 2), randn(T, 3, 3, 2, 3), randn(T, 2, 2, 3, 2)]
    W1 = CanonicalIMPO(W1s)
    W2s = [randn(T, 4, 2, 3, 2), randn(T, 3, 3, 4, 3), randn(T, 4, 2, 4, 2)]
    W2 = CanonicalIMPO(W2s)
    # hadamard 因子：键 [3,2,2] / [2,3,2]；zip 键 [6,6,4] → D = 6 无损
    ψ1h = CanonicalIMPS([randn(T, 2, 2, 3), randn(T, 3, 3, 2), randn(T, 2, 2, 2)])
    ψ2h = CanonicalIMPS([randn(T, 2, 2, 2), randn(T, 2, 3, 3), randn(T, 3, 2, 2)])

    # ---- compress（MPS）：非均匀键 bra（D=4 ≥ 全部键 ⇒ 初猜即原链）跑通两引擎
    for alg in (VOMPS(D = 4, maxiter = 300), IDMRG(D = 4, maxiter = 300))
        y, _, _ = compress(ψnu, alg)
        @test ismixedcanonical(y) && max_bonddim(y) == 4
        @test abs(dot(y, ψnu)) > 1 - 1e-10
    end
    # 真截断（D=2）：变分不低于逐键谱截断参照
    y2, _, _ = compress(ψnu, VOMPS(D = 2, maxiter = 300))
    ref2, _ = truncate!(copy(ψnu); trunc = truncdim(2))
    @test fidelity(y2, ψnu) ≥ fidelity(ref2, ψnu) - 1e-9
    @test fidelity(y2, ψnu) < 1 - 1e-6

    # ---- compress（MPO）：vectorize 的 MPS 视图通道（逐站融合物理腿）
    Wc, _, _ = compress(W, VOMPS(D = 3, maxiter = 300))
    refW, _ = truncate!(copy(W); trunc = truncdim(3))
    @test Wc isa CanonicalIMPO && ismixedcanonical(Wc) && max_bonddim(Wc) == 3
    @test fidelity(Wc, W) ≥ fidelity(refW, W) - 1e-9

    # ---- mult（mpo·mps）：无损对照 = 朴素 fuse 乘积串
    ref_mult = CanonicalIMPS([InfiniteMPSAlgorithms._mult_site(Ws[ℓ], As2[ℓ]) for ℓ in 1:3])
    for alg in (VOMPS(D = 12, maxiter = 300), IDMRG(D = 12, maxiter = 300))
        ym, _, _ = mult(W, ψ2nu, alg)
        @test ismixedcanonical(ym) && max_bonddim(ym) == 12
        @test abs(dot(ym, ref_mult)) > 1 - 1e-8
    end

    # ---- mult（mpo·mpo）：无损对照 = 朴素乘积算符
    ref_mm = CanonicalIMPO([InfiniteMPSAlgorithms._naive_mul_tensor(W1s[ℓ], W2s[ℓ])
                            for ℓ in 1:3])
    for alg in (VOMPS(D = 12, maxiter = 300), IDMRG(D = 12, maxiter = 300))
        P, _, _ = mult(W1, W2, alg)
        @test P isa CanonicalIMPO && ismixedcanonical(P) && max_bonddim(P) == 12
        @test fidelity(P, ref_mm) > 1 - 1e-8
    end

    # ---- hadamard：无损对照 = 朴素 zip 串
    ref_h = CanonicalIMPS([InfiniteMPSAlgorithms._naive_hadamard_tensor(ψ1h.AL[ℓ],
                                                                        ψ2h.AL[ℓ])
                           for ℓ in 1:3])
    for alg in (VOMPS(D = 6, maxiter = 300), IDMRG(D = 6, maxiter = 300))
        Hc, _, _ = hadamard(ψ1h, ψ2h, alg)
        @test ismixedcanonical(Hc) && max_bonddim(Hc) == 6
        @test abs(dot(Hc, ref_h)) > 1 - 1e-8
    end
end

@testset "IDMRG2：两站变分压缩（三通道）" begin
    # MPSKit `approximate` 家族的 IIDMRG2 移植（compress/mult/hadamard 三通道
    # 全开放）：两站窗口精确映射 + trunc 截断。与 VOMPS 共享同一变分不动点
    # ⇒ 结果逐射线一致；默认 trunc（alg_trunc 的 1e-13 cutoff）下无损。
    T = ComplexF64
    Random.seed!(49)
    ψ = randomimps(T, [2, 2]; D = 6)

    # compress：截断键维与 VOMPS 同不动点
    y2, _, _ = compress(ψ, IDMRG2(trunc = truncdim(4)))
    @test y2 isa CanonicalIMPS && ismixedcanonical(y2) && max_bonddim(y2) == 4
    ref4, _ = truncate!(copy(ψ); trunc = truncdim(4))
    @test abs(dot(y2, ψ)) ≥ abs(dot(ref4, ψ)) - 1e-9      # 变分 ≥ 谱截断
    yv, _, _ = compress(ψ, VOMPS(D = 4, maxiter = 300))
    @test abs(dot(y2, yv)) > 1 - 1e-8
    # 默认 trunc（cutoff 1e-13，初猜维数自动提取 ⇒ 不截断）无损
    yd, _, _ = compress(ψ, IDMRG2())
    @test abs(dot(yd, ψ)) > 1 - 1e-10
    # in-place：changebond 预处理从 alg.trunc 提取
    out = CanonicalIMPS(collect(ψ.AL))
    yo, _, _ = compress!(out, ψ, IDMRG2(trunc = truncdim(4)))
    @test max_bonddim(yo) == 4 && abs(dot(yo, yv)) > 1 - 1e-8
    # L = 3：三站胞同样收敛到 VOMPS 不动点
    ψ3 = randomimps(T, [2, 2, 2]; D = 6)
    y3, _, _ = compress(ψ3, IDMRG2(trunc = truncdim(4), maxiter = 300))
    yv3, _, _ = compress(ψ3, VOMPS(D = 4, maxiter = 300))
    @test max_bonddim(y3) == 4 && abs(dot(y3, yv3)) > 1 - 1e-8
    # 单胞约束（两站窗口定义）
    ψ1s = randomimps(T, [2]; D = 3)
    @test_throws ArgumentError compress(ψ1s, IDMRG2(trunc = truncdim(2)))

    # mult（mpo·mps / mpo·mpo）与 hadamard：IDMRG2 与 VOMPS 逐射线一致
    # （两站窗口映射对算符/zip 通道同样窗口最优；N=2 全 wrap 窗口覆盖）
    W1 = rand_denseimpo(T, [2, 2]; D = 2)
    W2 = rand_denseimpo(T, [2, 2]; D = 3)
    ψa = randomimps(T, [2, 2]; D = 3)
    for (D, maxit) in ((5, 200), (3, 300))               # 无损 + 有损
        ymv, _, _ = mult(W1, ψa, VOMPS(D = D, maxiter = maxit))
        ym2, _, _ = mult(W1, ψa, IDMRG2(trunc = truncdim(D), maxiter = maxit))
        @test max_bonddim(ym2) ≤ D && abs(dot(ym2, ymv)) > 1 - 1e-8
        # mpo·mpo：融合 (u·d) 视图上的两站分割
        ypv, _, _ = mult(W1, W2, VOMPS(D = D, maxiter = maxit))
        yp2, _, _ = mult(W1, W2, IDMRG2(trunc = truncdim(D), maxiter = maxit))
        @test yp2 isa CanonicalIMPO && abs(dot(yp2, ypv)) > 1 - 1e-8
        # zip 通道：共享物理腿的切片 batched 两站映射
        yhv, _, _ = hadamard(ψa, ψ, VOMPS(D = D, maxiter = maxit))
        yh2, _, _ = hadamard(ψa, ψ, IDMRG2(trunc = truncdim(D), maxiter = maxit))
        @test abs(dot(yh2, yhv)) > 1 - 1e-8
    end
    # in-place（IDMRG2 的 changebond 预处理同样从 trunc 提取、无维数方案跳过）。
    # 随机初猜下两引擎收敛到同质量解（IDMRG2 有时更优）
    out = CanonicalIMPO([randn(T, 3, 2, 3, 2), randn(T, 3, 2, 3, 2)])
    ypv, _, _ = mult(W1, W2, VOMPS(D = 3, maxiter = 300))
    rp = mult!(out, W1, W2, IDMRG2(trunc = truncdim(3), maxiter = 300))
    tgt = CanonicalIMPO(W1 * W2)
    @test max_bonddim(rp[1]) ≤ 3
    @test fidelity(rp[1], tgt) ≥ fidelity(ypv, tgt) - 1e-3
    # L = 3 的 zip 通道（4⊙3→4：双引擎逐射线一致）。已知限制：大键维随机
    # 因子（如 6⊙3）的有损 L=3 zip 下 IDMRG2 可收敛到 VOMPS 之下的近优不动点
    # （近简并谱 + Gauss–Seidel 两站轨迹，实测 f 0.78-0.83 vs 0.88-0.99）
    ψ3m = randomimps(T, [2, 2, 2]; D = 4)
    ψb3 = randomimps(T, [2, 2, 2]; D = 3)
    yh3v, _, _ = hadamard(ψ3m, ψb3, VOMPS(D = 4, maxiter = 300))
    yh32, _, _ = hadamard(ψ3m, ψb3, IDMRG2(trunc = truncdim(4), maxiter = 300))
    @test abs(dot(yh32, yh3v)) > 1 - 1e-8
end

# ---------------- mult!/compress!/hadamard! 完全对齐 ----------------
#
# 收敛信息经由内部函数取得：`_mult`/`_compress`/`_hadamard` 返回
# `(y, envs, info)`（info::IterativeConvergenceInfo，niter = 扫掠轮数）；
# 导出层（mult/compress/hadamard）与 in-place 版本均返回
# `(result, envs, info)`。

@testset "mult! ≡ compress!（完全对齐：同初态+同参数 → 同迭代数、终态一致）" begin
    # 语义对齐：mult!(out, W, ψ, alg)（compute-on-the-fly 通道）与
    # compress!(out, W*NonCanonicalIMPS / W*W2, alg)（naive 乘积压缩通道）优化的是
    # 同一目标射线——同初态+同算法参数下迭代数与解（ray 意义）逐一相等。
    # （实现注记：compress 的 mpo 目标视图取 CanonicalIMPO 的 **AL 家族**——
    #   其周期 trace 才是算符串 wavefunction；AC 家族携带 C 加权，会定义另
    #   一个变分问题。）
    T = ComplexF64
    Random.seed!(50)
    W = rand_denseimpo(T, [2, 2]; D = 3)
    ψ = randomimps(T, [2, 2]; D = 4)
    W2 = rand_denseimpo(T, [2, 2]; D = 2)
    Wraw = W * W2
    D0 = 3
    ψraw = W * NonCanonicalIMPS(collect(ψ.AL))
    for alg in (VOMPS(D = D0, tol = 1e-12, maxiter = 300),
                IDMRG(D = D0, tol = 1e-12, maxiter = 300),
                IDMRG2(trunc = truncdim(D0), tol = 1e-12, maxiter = 300))
        # mpo·mps（同初态：mult 通道 out1 ≡ compress 通道 envs.bra = out2）
        out1 = randomimps(T, [2, 2]; D = D0)
        out2 = copy(out1)
        y1, _, i1 = mult!(out1, W, ψ, alg)
        ket = CanonicalIMPS(collect(ψraw.As))
        envs2 = OverlapCache(out2, ket, alg.alg_environments)
        _, i2 = InfiniteMPSAlgorithms.compression_sweeps!(envs2, alg)
        y2 = envs2.bra                                                     # 引擎已归一化
        @test i1.niter == i2.niter
        v1 = vec(_dense_mps_repr(y1))
        v2 = vec(_dense_mps_repr(y2))
        ls = dot(v2, v1) / dot(v2, v2)
        @test norm(v1 .- ls .* v2) / norm(v1) < 1e-10

        # mpo·mpo
        m1 = randomimpo(T, [2, 2]; D = D0)
        m2 = copy(m1)
        p0 = m1
        z1, _, j1 = mult!(p0, W, W2, alg)
        ketw = CanonicalIMPS(InfiniteMPSAlgorithms.vectorize(Wraw).As)
        envs3 = OverlapCache(vectorize(m2), ketw, alg.alg_environments)
        _, j2 = InfiniteMPSAlgorithms.compression_sweeps!(envs3, alg)
        z2 = InfiniteMPSAlgorithms.devectorize(envs3.bra)
        @test j1.niter == j2.niter
        w1 = vectorize(z1)
        w2 = vectorize(z2)
        # 同迭代数 + fidelity → 1（两路径环境重解的 round-off ~1e-10）
        @test fidelity(w1, w2) > 1 - 1e-8
    end
end

@testset "compress!（naive ⊙ 目标）≡ hadamard!（完全对齐）" begin
    # compress!(out, ⊙naive 乘积, alg)（naive zip 压缩通道）与
    # hadamard!(out, ψ1, ψ2, alg)（因子化 zip 通道）优化同一目标射线——
    # 同初态+同算法参数下迭代数与解（ray 意义）逐一相等（窗口张量与环境的
    # 通道收缩序差只余 round-off）。IDMRG2 的两站窗口同款对齐。
    T = ComplexF64
    Random.seed!(52)
    ψ1 = randomimps(T, [2, 2]; D = 3)
    ψ2 = randomimps(T, [2, 2]; D = 4)
    hd = NonCanonicalIMPS(collect(ψ1.AL)) ⊙ NonCanonicalIMPS(collect(ψ2.AL))
    D0 = 6
    for alg in (VOMPS(D = D0, tol = 1e-12, maxiter = 300),
                IDMRG(D = D0, tol = 1e-12, maxiter = 300),
                IDMRG2(trunc = truncdim(D0), tol = 1e-12, maxiter = 300))
        out1 = randomimps(T, [2, 2]; D = D0)
        out2 = copy(out1)
        y1, _, i1 = hadamard!(out1, ψ1, ψ2, alg)
        y2, _, i2 = compress!(out2, hd, alg)
        @test i1.niter == i2.niter
        v1 = vec(_dense_mps_repr(y1))
        v2 = vec(_dense_mps_repr(y2))
        ls = dot(v2, v1) / dot(v2, v2)
        @test norm(v1 .- ls .* v2) / norm(v1) < 1e-10
    end
end

@testset "copyphyims：hadamard ≡ mult（完全对齐）" begin
    # copyphyims(ψ1) 把 ψ1 变成物理对角的算符链（对齐 FiniteMPSAlgorithms 的
    # copyphydims）；把它作用到 ψ2 上（mult 通道）与 ψ1⊙ψ2（hadamard 通道）
    # 是同一目标——严格波形相等，变分路径同初态+同参数下同迭代数、终态一致
    # （ray 意义）。
    T = ComplexF64
    Random.seed!(51)
    ψ1 = randomimps(T, [2, 2]; D = 3)
    ψ2 = randomimps(T, [2, 2]; D = 4)
    W1 = copyphyims(NonCanonicalIMPS(collect(ψ1.AL)))

    # 严格层面：copyphyims(ψ1) * ψ2 与 ⊙(NonCanonicalIMPS) 波形一致
    hd = NonCanonicalIMPS(collect(ψ1.AL)) ⊙ NonCanonicalIMPS(collect(ψ2.AL))
    mp = W1 * NonCanonicalIMPS(collect(ψ2.AL))
    @test _dense_trace(collect(hd)) ≈ _dense_trace(collect(mp)) atol = 1e-10

    # 变分层面（mult! ≡ hadamard!，同初态+同参数 → 同迭代数、终态一致）：
    # mult!(out, copyphyims(ψ1), ψ2, alg) ≡ hadamard!(out, ψ1, ψ2, alg)
    D0 = 6
    for alg in (VOMPS(D = D0, tol = 1e-12, maxiter = 300),
                IDMRG(D = D0, tol = 1e-12, maxiter = 300))
        out1 = randomimps(T, [2, 2]; D = D0)
        out2 = copy(out1)
        y1, _, i1 = mult!(out1, W1, ψ2, alg)
        y2, _, i2 = hadamard!(out2, ψ1, ψ2, alg)
        @test i1.niter == i2.niter
        v1 = vec(_dense_mps_repr(y1))
        v2 = vec(_dense_mps_repr(y2))
        ls = dot(v2, v1) / dot(v2, v2)
        @test norm(v1 .- ls .* v2) / norm(v1) < 1e-8
    end
end

@testset "dense ≡ canonical 输入（compress/mult/hadamard 直接吃 AbstractInfinite*）" begin
    # dense 类型经 getproperty 家族视图（AL/AR/AC 周期视图 + C 单位矩阵视图）
    # 直接进入环境与局部映射（不做任何规范转换）：同一射线的 dense/canonical
    # 输入定义同一变分问题，输出类型恒为 CanonicalIMPS/CanonicalIMPO，终态在
    # 收敛精度内一致（不同初猜的轨迹差只余 round-off）。
    T = ComplexF64
    Random.seed!(55)
    ψraw = [randn(T, 4, 2, 4), randn(T, 4, 2, 4)]
    ψc = CanonicalIMPS(ψraw)
    ψd = NonCanonicalIMPS(collect(ψc.AR))             # 同射线的 dense 表示
    ψ2raw = [randn(T, 3, 2, 3), randn(T, 3, 2, 3)]
    ψ2c = CanonicalIMPS(ψ2raw)
    ψ2d = NonCanonicalIMPS(collect(ψ2c.AR))
    Wd = rand_denseimpo(T, [2, 2]; D = 3)
    Wc = CanonicalIMPO(collect(Wd.Ws))
    W2d = rand_denseimpo(T, [2, 2]; D = 2)
    W2c = CanonicalIMPO(collect(W2d.Ws))

    "两结果的 ray 残差（dense 周期 trace 表示，规范与尺度不变）。"
    function _rayres(x, y)
        vx = vec(_dense_mps_repr(x))
        vy = vec(_dense_mps_repr(y))
        ls = dot(vy, vx) / dot(vy, vy)
        return norm(vx .- ls .* vy) / norm(vx)
    end

    for alg in (VOMPS(D = 3, tol = 1e-12, maxiter = 300),
                IDMRG(D = 3, tol = 1e-12, maxiter = 300))
        # compress（MPS 目标）
        yc, _, ic = compress(ψc, alg)
        yd, _, id = compress(ψd, alg)
        @test yc isa CanonicalIMPS && yd isa CanonicalIMPS
        @test ic.converged && id.converged
        @test _rayres(yc, yd) < 1e-8
        # compress（MPO 目标：dense 为纯融合视图目标，canonical 携带规范）
        zc, _, _ = compress(Wc, alg)
        zd, _, _ = compress(Wd, alg)
        @test zc isa CanonicalIMPO && zd isa CanonicalIMPO
        @test _rayres(vectorize(zc), vectorize(zd)) < 1e-6
        # mult（mpo·mps）：输出恒 CanonicalIMPS
        m1c, _, _ = mult(Wc, ψc, alg)
        m1d, _, _ = mult(Wd, ψd, alg)
        @test m1c isa CanonicalIMPS && m1d isa CanonicalIMPS
        @test _rayres(m1c, m1d) < 1e-6
        # mult（mpo·mpo）：输出恒 CanonicalIMPO
        m2c, _, _ = mult(Wc, W2c, alg)
        m2d, _, _ = mult(Wd, W2d, alg)
        @test m2c isa CanonicalIMPO && m2d isa CanonicalIMPO
        @test _rayres(vectorize(m2c), vectorize(m2d)) < 1e-6
        # hadamard：输出恒 CanonicalIMPS
        hc, _, _ = hadamard(ψc, ψ2c, alg)
        hd, _, _ = hadamard(ψd, ψ2d, alg)
        @test hc isa CanonicalIMPS && hd isa CanonicalIMPS
        @test _rayres(hc, hd) < 1e-6
    end
end

@testset "inplace 类型提升兜底：实 out 无法表示复通道解 → 首个返回值为更新 bra" begin
    # 通道算术类型 = 环境 eltype（缓存构造器把 bra 槽提升到该类型）：复输入使
    # 通道为复，实 out 无法原地表示通道解——mult!/compress!/hadamard! 的第一个
    # 返回值应为提升后的更新 bra（envs.bra）本身，out 不写回（仅 changebond!
    # 预处理生效）。纯实输入下 leading vector 复化的场景走同一代码路径。
    T = ComplexF64
    Random.seed!(57)
    W = rand_denseimpo(Float64, [2, 2]; D = 2)
    W2 = rand_denseimpo(Float64, [2, 2]; D = 2)
    ψc = randomimps(T, [2, 2]; D = 2)
    ψr = randomimps(Float64, [2, 2]; D = 2)

    # mult!（mpo·mps）：严格目标键维 4，D = 4 精确（VOMPS/IDMRG 双引擎）；
    # 严格代数不接受混合 eltype，参考侧把 W 提升为复
    Wc = NonCanonicalIMPO([ComplexF64.(w) for w in W.Ws])
    yexact = apply_exact(Wc, ψc)
    for alg in (VOMPS(D = 4, tol = 1e-12, maxiter = 200),
                IDMRG(D = 4, tol = 1e-12, maxiter = 200))
        out = randomimps(Float64, [2, 2]; D = 4)
        y1, envs1, _ = mult!(out, W, ψc, alg)
        @test y1 === envs1.bra && scalartype(y1) == T
        @test eltype(out.AL[1]) == Float64
        @test fidelity(y1, yexact) > 1 - 1e-8
    end

    # mult!（mpo·mpo）
    m0 = randomimpo(Float64, [2, 2]; D = 4)
    z1, envsz, _ = mult!(m0, W, W2, VOMPS(D = 4, tol = 1e-12, maxiter = 200))
    @test z1 === envsz.bra && z1 isa CanonicalIMPO && scalartype(z1) == T
    @test eltype(m0.AL[1]) == Float64
    dz = vec(_dense_mpo_repr(noncanonical(z1)))
    W2c = NonCanonicalIMPO([ComplexF64.(w) for w in W2.Ws])
    dref = vec(_dense_mpo_repr(Wc * W2c))
    ls = dot(dref, dz) / dot(dref, dref)
    @test norm(dz .- ls .* dref) / norm(dref) < 1e-8

    # compress!（复 ket 目标）
    out2 = randomimps(Float64, [2, 2]; D = 2)
    y2, envs2, _ = compress!(out2, ψc, VOMPS(D = 2, tol = 1e-12, maxiter = 200))
    @test y2 === envs2.bra && scalartype(y2) == T
    @test eltype(out2.AL[1]) == Float64
    @test fidelity(y2, ψc) > 1 - 1e-8

    # hadamard!（复因子）：精确参考 = ψr ⊙ ψc（严格 zip，键维 4）
    out3 = randomimps(Float64, [2, 2]; D = 4)
    y3, envs3, _ = hadamard!(out3, ψr, ψc, VOMPS(D = 4, tol = 1e-12, maxiter = 200))
    @test y3 === envs3.bra && scalartype(y3) == T
    @test eltype(out3.AL[1]) == Float64
    hexact = NonCanonicalIMPS([ComplexF64.(a) for a in collect(ψr.AL)]) ⊙
             NonCanonicalIMPS(collect(ψc.AL))
    @test fidelity(noncanonical(y3), hexact) > 1 - 1e-8
end

@testset "forcereal：实输入的环境实数域投影（alg_environments 开关）" begin
    # alg_environments 的 forcereal = true：实输入下解出的复边界经 _realify!
    # 强投实（最大模元相位固定 + real 投影，InfiniteTEMPO 对齐）——通道全程
    # 实算术、输出 eltype 恒实；默认 false 行为不变（实输入的复 leading
    # vector 照常升复）；复输入不受 forcereal 影响。
    T = Float64
    Random.seed!(91)
    Wr = rand_denseimpo(T, [2, 2]; D = 3)
    ψr = randomimps(T, [2, 2]; D = 3)
    Wc = rand_denseimpo(ComplexF64, [2, 2]; D = 3)
    env_r = (tol = 1e-8, maxiter = 200, forcereal = true)
    env_d = (tol = 1e-8, maxiter = 200)

    # 默认（false）：实输入下行为与既有完全一致（本例环境复化 → 复输出）
    y_def, _, _ = mult(Wr, ψr, VOMPS(D = 4, alg_environments = env_d))
    # forcereal = true：三通道输出恒实，且与默认解同射线（投影只改域不改方向）
    y_fc, _, _ = mult(Wr, ψr, VOMPS(D = 4, alg_environments = env_r))
    @test scalartype(y_fc) == Float64
    @test fidelity(y_fc, y_def) > 1 - 1e-8
    # DynamicTol 包装形态的 forcereal 穿透
    y_dyn, _, _ = mult(Wr, ψr, IDMRG(D = 4,
                                     alg_environments = DynamicTol(env_r)))
    @test scalartype(y_dyn) == Float64
    y2fc, _, _ = mult(Wr, ψr, IDMRG2(trunc = truncdim(4), alg_environments = env_r))
    @test scalartype(y2fc) == Float64
    # compress / hadamard
    ycfc, _, _ = compress(ψr, VOMPS(D = 2, alg_environments = env_r))
    @test scalartype(ycfc) == Float64
    yhfc, _, _ = hadamard(ψr, randomimps(T, [2, 2]; D = 3),
                          VOMPS(D = 6, alg_environments = env_r))
    @test scalartype(yhfc) == Float64
    # 复输入：forcereal 不起作用（输出仍复）
    y_cin, _, _ = mult(Wc, ψr, VOMPS(D = 4, alg_environments = env_r))
    @test scalartype(y_cin) == ComplexF64
    # Defaults.alg_environments 携带 forcereal = false 字段（默认行为不变；
    # 默认 dynamic_tols = true 返回 DynamicTol 包装，经 _forcereal 穿透读取）
    @test InfiniteMPSAlgorithms._forcereal(Defaults.alg_environments()) == false
end

@testset "IDMRG2：融合引擎 ≡ deprecated 模板（单迭代输出+环境严格一致）" begin
    # 两引擎为同一收缩图的分解重排：同初态、maxiter = 1（tol = 0 强制恰好
    # 一轮），出口同为 `_rebuild` + `recalculate!`——输出态逐张量一致、
    # 环境射线一致（eigsolve leading vector 的相位/尺度自由按最优射线对齐）。
    T = ComplexF64
    Random.seed!(20261013)
    ψt = randomimps(T, [2, 2]; D = 6)
    x0 = randomimps(T, [2, 2]; D = 3)
    alg = IDMRG2(trunc = truncdim(3), tol = 0.0, maxiter = 1)
    envs1 = OverlapCache(copy(x0), ψt, alg.alg_environments)
    envs2 = OverlapCache(copy(x0), ψt, alg.alg_environments)
    InfiniteMPSAlgorithms.compression_sweeps!(envs1, alg)
    invoke(InfiniteMPSAlgorithms.deprecated_compression_sweeps!,
           Tuple{InfiniteMPSAlgorithms.CompressionEnvironments, IDMRG2}, envs2, alg)
    y1, y2 = envs1.bra, envs2.bra
    @test maximum(maximum(abs, y1.AL[ℓ] - y2.AL[ℓ]) for ℓ in 1:2) < 1e-10
    @test maximum(norm(y1.C[ℓ] - y2.C[ℓ]) for ℓ in 1:2) < 1e-11
    # 环境逐位或射线一致（eigsolve leading vector 的相位/尺度自由按最优射线对齐）
    for ℓ in 1:2, (A, B) in ((envs1.lefts[ℓ], envs2.lefts[ℓ]),
                             (envs1.rights[ℓ], envs2.rights[ℓ]))
        a, b = vec(A), vec(B)
        c = dot(b, a) / dot(b, b)
        @test norm(A - B) / norm(B) < 1e-9 || norm(a .- c .* b) / norm(a) < 1e-9
    end
end

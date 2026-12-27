# =====================================================================
# 算符代数变换：vectorize / devectorize / superoperator
#
# 约定：MPO 物理腿融合 f = u + du·(d - 1)（bra/行腿 u 为快指标，与
# vectorize 的 raw-string 重载一致；Julia 列主序下就是 reshape(X, :)）；
#   superoperator(:left)  = W ⊗ I（W 在慢/bra 通道）：𝓦·vec(X) = vec(W·X)
#   superoperator(:right) = I ⊗ Wᵀ（Wᵀ 在快/ket 通道）：𝓦·vec(X) = vec(X·W)
# 组合（mult 精确路径）：
#   mult(superoperator(W1, :left),  vectorize(W2)) == vectorize(W1·W2)
#   mult(superoperator(W2, :right), vectorize(W1)) == vectorize(W1·W2)
# =====================================================================

@testset "vectorize / devectorize / superoperator" begin
    T = ComplexF64
    Random.seed!(2026)

    @testset "vectorize ⇄ devectorize 精确往返" begin
        Ws = [randn(T, 3, 2, 3, 2), randn(T, 3, 2, 3, 2)]      # L=2, d=2, 键 3→3→3
        Wc = CanonicalIMPO(Ws)
        ψ = vectorize(Wc)
        @test ψ isa CanonicalIMPS
        @test ismixedcanonical(ψ)                               # 规范族逐位携带
        @test phydims(ψ) == [4, 4]                              # 物理腿融合 d²
        @test bonddim(ψ, 1) == bonddim(Wc, 1)                   # 键维不变
        # 纯 reshape：融合张量与规范族自身的 vectorize 逐位相等
        @test collect(parent(ψ.AL)) == vectorize(collect(Wc.AL))
        @test collect(parent(ψ.AC)) == vectorize(collect(Wc.AC))
        # 精确往返
        W2 = devectorize(ψ)
        @test W2 isa CanonicalIMPO
        @test collect(W2.AL) == collect(Wc.AL)
        @test collect(W2.AR) == collect(Wc.AR)
        @test collect(W2.C) == collect(Wc.C)
        @test collect(W2.AC) == collect(Wc.AC)
    end

    @testset "vectorize ⇄ devectorize 逐站异构物理维" begin
        # 局域方算符（du == dd）但 r 逐站不同：d=2 与 d=3 混排（unit cell = 3）
        Ws = [randn(T, 3, 2, 3, 2), randn(T, 3, 3, 3, 3), randn(T, 3, 2, 3, 2)]
        Wc = CanonicalIMPO(Ws)
        ψ = vectorize(Wc)
        @test phydims(ψ) == [4, 9, 4]
        W2 = devectorize(ψ)
        @test W2 isa CanonicalIMPO
        @test collect(W2.AL) == collect(Wc.AL)          # 纯 reshape + C 复用
        @test collect(W2.AR) == collect(Wc.AR)
        @test collect(W2.C) == collect(Wc.C)
        @test collect(W2.AC) == collect(Wc.AC)
        # 融合维非完全平方（违反局域方算符假定）报错
        @test_throws ArgumentError devectorize(CanonicalIMPS([randn(T, 3, 6, 3)]))
    end

    @testset "vectorize ⇄ devectorize（Dense 路径：纯融合、不规范化）" begin
        # 局域方算符但 r 逐站不同；Dense 路径不做任何规范化
        Ws = [randn(T, 3, 2, 3, 2), randn(T, 3, 3, 3, 3)]
        W = NonCanonicalIMPO(Ws)
        ψ = vectorize(W)
        @test ψ isa NonCanonicalIMPS
        @test phydims(ψ) == [4, 9]
        @test collect(ψ.As) == vectorize(Ws)        # 纯融合视图（逐位）
        W2 = devectorize(ψ)
        @test W2 isa NonCanonicalIMPO
        @test collect(W2.Ws) == Ws                  # 精确往返
    end

    @testset "superoperator 约定（单点矩阵级）" begin
        d = 2
        W4 = randn(T, 1, d, 1, d)
        Wm = W4[1, :, 1, :]                          # d×d 算符矩阵
        X = randn(T, d, d)
        vX = reshape(X, :)                           # f = u + d(d-1)（列主序）
        𝓦L = superoperator(NonCanonicalIMPO([W4]); side = :left)[1]
        vout = reshape(𝓦L, d * d, d * d) * vX
        @test reshape(vout, d, d) ≈ Wm * X           # :left ⇒ vec(W·X)
        𝓦R = superoperator(NonCanonicalIMPO([W4]); side = :right)[1]
        vout2 = reshape(𝓦R, d * d, d * d) * vX
        @test reshape(vout2, d, d) ≈ X * Wm          # :right ⇒ vec(X·W)
        @test_throws ArgumentError superoperator(NonCanonicalIMPO([W4]); side = :bogus)
        # 非方算符拒绝（NonCanonicalIMPO 构造即报物理维不匹配）
        @test_throws DimensionMismatch NonCanonicalIMPO([randn(T, 1, 2, 1, 3)])
    end

    @testset "mpo1·mpo2 的两条 mpo·mps 路径" begin
        W1 = NonCanonicalIMPO([randn(T, 3, 2, 3, 2), randn(T, 3, 2, 3, 2)])
        W2 = NonCanonicalIMPO([randn(T, 3, 2, 3, 2), randn(T, 3, 2, 3, 2)])
        P = collect((W1 * W2).Ws)                    # 严格 MPO 乘积（参考）
        ψref = vectorize(CanonicalIMPO(P))
        # 严格施加（W * ψ 的规范代表；二参数 mult 已删除，等价表达）
        apply_exact(W, ψ) = CanonicalIMPS((W * NonCanonicalIMPS(collect(ψ.AL))).As)
        # a) 𝓦_L(W1) 作用在 vec(W2)
        ψa = apply_exact(superoperator(W1; side = :left),
                         vectorize(CanonicalIMPO(W2)))
        # b) 𝓦_R(W2) 作用在 vec(W1)
        ψb = apply_exact(superoperator(W2; side = :right),
                         vectorize(CanonicalIMPO(W1)))
        @test fidelity(ψa, ψref) ≈ 1 atol = 1e-9          # Hilbert–Schmidt 内积下同态
        @test fidelity(ψb, ψref) ≈ 1 atol = 1e-9
        @test fidelity(ψa, ψb) ≈ 1 atol = 1e-9
        # MPO 版 fidelity：devectorize 回算符后的 HS 保真度
        @test fidelity(devectorize(ψa), CanonicalIMPO(P)) ≈ 1 atol = 1e-9
    end

    @testset "superoperator / transpose（双通道乘积）" begin
        W = NonCanonicalIMPO([randn(T, 3, 2, 3, 2), randn(T, 3, 2, 3, 2)])
        I2m = identityimpo(T, [2, 2])
        # 双通道乘积与单参 superoperator 表达逐位一致
        @test superoperator(W; side = :left).Ws == superoperator(W, I2m).Ws
        @test superoperator(W; side = :right).Ws == superoperator(I2m, transpose(W)).Ws
        # transpose：逐 site 矩阵级 + 往返
        X4 = randn(T, 1, 2, 1, 2)
        @test collect(transpose(NonCanonicalIMPO([X4]))[1])[1, :, 1, :] == transpose(X4[1, :, 1, :])
        @test transpose(transpose(W)).Ws == W.Ws
        # 单点矩阵级（a 腿快 ⇒ 矩阵级 = Base.kron(B, A)）
        Y4 = randn(T, 1, 2, 1, 2)
        K = superoperator(NonCanonicalIMPO([X4]), NonCanonicalIMPO([Y4]))
        @test reshape(collect(K[1]), 4, 4) == kron(Y4[1, :, 1, :], X4[1, :, 1, :])
        # 多 site：物理维相乘、键维相乘
        K2 = superoperator(W, W)
        @test phydims(K2) == [4, 4]
        @test [bonddim(K2, ℓ) for ℓ in 1:2] == [9, 9]
        # 单胞长度不一致报错
        @test_throws DimensionMismatch superoperator(W, NonCanonicalIMPO([randn(T, 1, 2, 1, 2)]))
    end
end

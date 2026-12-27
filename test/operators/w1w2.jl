@testset "W^I / W^II 时间演化" begin
    T = ComplexF64
    Hxxz = heisenberg_xxz(T = T)   # (; mpo, bulk, hamiltonian)
    HJ = Hxxz.hamiltonian   # Schur 哈密顿量（能量断言用）
    bulk = Hxxz.bulk
    dt = 0.01
    ψ0 = randomimps(T, [2, 2]; D = 8)
    e0 = real(expectationvalue(ψ0, HJ) / 2)

    # 严格施加（W * ψ 的规范代表；二参数 mult 已删除，等价表达）
    apply_exact(W, ψ) = CanonicalIMPS((W * NonCanonicalIMPS(collect(ψ.AL))).As)

    # 恒等哈密顿量：WI 演化 MPO = 恒等，mult 后状态不变
    # （timeevompo(::SparseIMPO)；δ = -im·dt 即实时演化 exp(-i·H·dt)）
    empty_bulk = bulk_mpo(zeros(T, 2, 2), Tuple{Float64,Matrix{T},Matrix{T}}[])
    Ievo = timeevompo(SparseIMPO([empty_bulk]), -im * dt, WI())
    outψ = apply_exact(Ievo, ψ0)
    @test abs(real(expectationvalue(outψ, HJ) / 2) - e0) < 1e-10

    # WII：能量守恒（阈值覆盖 WII MPO 自身的 O(dt) 能量不守恒：精确施加实测
    # ~1.9e-5 @ dt=0.01，随 dt 线性缩放；VOMPS 施加额外偏差同量级）
    W2 = timeevompo(SparseIMPO([bulk]), -im * dt, WII())
    out2ψ = apply_exact(W2, ψ0)
    @test abs(real(expectationvalue(out2ψ, HJ) / 2) - e0) < 1e-4

    # WI 精度：误差量级 = WI MPO 自身的 O(dt) 能量不守恒（精确施加实测 ~1.6e-5，
    # 与 WII 同量级，故不做 err1 > err2 排序断言）
    W1 = timeevompo(SparseIMPO([bulk]), -im * dt, WI())
    out1ψ = apply_exact(W1, ψ0)
    err1 = abs(real(expectationvalue(out1ψ, HJ) / 2) - e0)
    @test err1 < 1e-4

    # timeevompo 直接接受 Schur 哈密顿量；阈值同上（MPO 自身误差）
    W2h = timeevompo(HJ, -im * dt, WII())
    out3ψ = apply_exact(W2h, ψ0)
    @test abs(real(expectationvalue(out3ψ, HJ) / 2) - e0) < 1e-4

    # MPO 压缩：恒等 MPO 压到 D=1（本包扩展，MPSKit 无对标）。压缩保真度
    # （HS ray 保真度）是规范不变的；输出的逐 site 相位是压缩本征解的规范
    # 自由度（MPSKit 同样不钉定本征解相位），期望值等规范依赖量不作断言。
    I2 = identityimpo(T, [2, 2])
    comp, _, _ = compress(I2, VOMPS(D = 1))
    @test comp isa CanonicalIMPO && max_bonddim(comp) == 1
    @test fidelity(comp, CanonicalIMPO(I2)) ≈ 1 atol = 1e-8
end

include("sigma_parity.jl")
include("../ji/SigmaAdjoint.jl")
using .SigmaAdjoint

@testset "Uniform mixed-phase condensation vs JS" begin
    moist = deepcopy(s)
    condense!(moist,m)
    open(only(ARGS)*".condensation") do io
        for key in (:θ,:q,:qc)
            expected = read!(io,similar(s[key]))
            println(key," condensation max error ",maximum(abs.(moist[key]-expected)))
            @test isapprox(moist[key],expected,rtol=1e-10)
        end
        @test eof(io)
    end
    @test minimum(moist.q) >= 0
    @test minimum(moist.qc) >= 0
    @test moist.q + moist.qc ≈ s.q + s.qc
    SigmaDynamics.hydrostatic!(scratch.work,m,s)
    enthalpy(x) = 1003.5 .* x.θ .* scratch.work.ex .+ 2.5e6 .* x.q
    @test maximum(abs.(enthalpy(s) - enthalpy(moist))) < 1e-8
end

@testset "Reverse donor-cell RK4 and condensation" begin
    grid = merge(m,(donor=true,condensation=true))
    seed = state_like(s)
    seed.qc .= reshape(sin.(1:length(s.qc)),size(s.qc))
    bar = reverse_step(grid,s,300.0,seed)
    function objective(x)
        atmospheric_step!(result,scratch,grid,x,300.)
        sum(result.qc .* seed.qc)
    end
    for key in keys(s)
        v = reshape(cos.((1:length(s[key])).*0.003),size(s[key]))
        h = (ps=1e-2,θ=1e-5,u=1e-5,q=1e-10,qc=1e-10)[key]
        a,b = deepcopy(s),deepcopy(s)
        a[key] .+= h .* v
        b[key] .-= h .* v
        fd = (objective(a) - objective(b))/(2*h)
        ad = sum(bar[key].*v)
        println(key," finite ",fd," adjoint ",ad)
        @test isapprox(fd,ad,rtol=3e-4,atol=1e-10)
        @test all(isfinite,bar[key])
    end
end

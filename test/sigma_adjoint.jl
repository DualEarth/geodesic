include("sigma_parity.jl")
include("../ji/SigmaAdjoint.jl")
using .SigmaAdjoint

@testset "Atmospheric reverse mode vs centered differences" begin
    seed=state_like(s)
    seed.qc .= reshape(sin.(1:length(s.qc)),size(s.qc))
    seed.q .= reshape(cos.(1:length(s.q)),size(s.q))
    bar = reverse_step(m,s,300.0,seed)
    function loss(x)
        y = state_like(x)
        rk4!(y,scratch,m,x,300.)
        sum(y.qc .* seed.qc)+sum(y.q .* seed.q)
    end
    for name in keys(s)
        v = reshape(sin.((1:length(s[name])).*0.003),size(s[name]))
        h = (ps=0.1,θ=1e-3,u=1e-3,q=1e-7,qc=1e-7)[name]
        a,b = deepcopy(s),deepcopy(s)
        a[name] .+= h .* v
        b[name] .-= h .* v
        finite = (loss(a)-loss(b))/(2*h)
        adjoint = sum(bar[name].*v)
        println(name," finite ",finite," adjoint ",adjoint)
        @test isapprox(finite,adjoint,rtol=1e-4,atol=1e-10)
        @test all(isfinite,bar[name])
    end
end

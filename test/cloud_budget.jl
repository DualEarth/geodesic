using Test, CUDA
include("../ji/CloudForecast.jl")
include("../ji/SigmaDynamics.jl")
include("../ji/SigmaAdjoint.jl")
include("../ji/SigmaWindow.jl")
include("../ji/Atmosphere.jl")
include("../ji/GPUWindow.jl")
using .Atmosphere
CUDA.allowscalar(false)

@testset "CUDA budget seeds and bounded vapor proposal" begin
    m,s = SigmaDynamics.read_sigma(joinpath(first(ARGS),"sigma.dat"))
    model = build(m,337.5;gpu=true,dynamics=false,budget=true)
    load_state!(model,s)
    forward!(model)
    data = values_of(model.budget.initial)
    expected = s.ps .* (s.q*m.ds) ./ 9.806
    @test Array(data.vapor) ≈ expected
    @test Array(data.cloud) ≈ s.ps .* (s.qc*m.ds) ./ 9.806
    @test all(isfinite,data.enthalpy)
    weight = CuArray(m.area./sum(m.area))
    seed = map(zero,values_of(model.output))
    bar = backward!(model,seed;budget=(;initial=(;enthalpy=weight)))
    @test all(v -> all(isfinite,v),bar)
    dq = Array(bar.q)
    @test dq ≈ (Array(weight).*s.ps*transpose(m.ds)).*(Atmosphere.lv/9.806)
    @test all(iszero,bar.qc)
    @test all(isfinite,bar.ps) && maximum(abs,bar.ps)>0
    @test all(isfinite,bar.θ) && maximum(abs,bar.θ)>0
    # A pressure perturbation changes both mass and the Exner conversion.
    for (name,δ) in ((:ps,0.1),(:θ,1e-3),(:q,1e-7))
        direction = CuArray(fill(δ,size(s[name])))
        adjoint = sum(bar[name].*direction)
        function objective(sign)
            load_state!(model,s)
            model.input[name].value .+= sign.*direction
            forward!(model)
            sum(data.enthalpy.*weight)
        end
        @test isapprox((objective(1.)-objective(-1.))/2,adjoint;rtol=1e-7)
    end
    v = reshape(sin.(1:length(s.q)),size(s.q))
    grad = (;q=v)
    cpu = SigmaWindow.redistribute_vapor(m,s,grad,0.02)
    geom = map(CuArray,(;area=m.area,ds=m.ds,σ=m.σ))
    step = GPUWindow.proposal(geom,map(CuArray,s),map(CuArray,grad),sum(m.area),0.02)
    q = Array(step.q)
    @test isapprox(q,cpu.q;rtol=1e-12,atol=1e-14)
    @test minimum(q)>=0
    @test maximum(abs.(q.-s.q))>0
    @test maximum(abs.((q.-s.q)*m.ds .* s.ps ./ 9.806))<1e-10
    @test maximum(max.(q.-s.q,0.)*m.ds .* s.ps ./ 9.806)<=0.02+1e-10
end

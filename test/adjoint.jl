using Test
include("../ji/CloudForecast.jl")
include("../ji/Assimilation.jl")
using .CloudForecast, .Assimilation
include("../ji/Sensitivities.jl")
using .Sensitivities

@testset "Window adjoint on the geodesic grid" begin
    a = read_analysis(joinpath(only(ARGS),"initial.dat"))
    c = length(a.observed)
    masks = repeat(a.observed,1,3)
    masks[:,2] .= -1
    w = Window(a,masks)
    x = reshape(sin.(1:3c),c,3)
    y = reshape(cos.((1:3c).*0.2),c,3)
    dx,dy = similar(x),similar(y)
    step!(dx,x,w.grid.neighbor,w.rate,10800/w.steps)
    transpose_step!(dy,y,w.grid.neighbor,w.rate,10800/w.steps)
    @test sum(dx.*y) ≈ sum(x.*dy) atol=1e-9
    control = 0.45 .+ 0.12 .* x
    cost,grad,_ = objective_gradient(w,control)
    for col in 1:3
        d=zeros(c,3)
        d[:,col] .= y[:,col]
        epsilon = 1e-4
        fd = (first(objective_gradient(w,control+epsilon*d)) -
              first(objective_gradient(w,control-epsilon*d)))/(2epsilon)
        @test fd ≈ sum(d.*grad) rtol=1e-6 atol=1e-6
    end
    back = copy(grad[:,1])
    w.observations[:,end] .= -1
    @test maximum(abs.(back-objective_gradient(w,control)[2][:,1])) > 1e-3
    w.observations[:,end] .= a.observed
    result=solve(w;iterations=10)
    @test last(result.trace).cost < first(result.trace).cost
    @test last(result.trace).mae < first(result.trace).mae
    @test all(diff([r.cost for r in result.trace]) .< 0)
    @test all(v -> 0<=v<=1, result.estimates)
    @test trajectory(w,result.control) == result.estimates
end

@testset "Gradients of window loss with respect to physical inputs" begin
    a = read_analysis(joinpath(only(ARGS),"initial.dat"))
    obs = repeat(a.observed,1,3)
    v = background_gradient(a,obs)
    ps,qc,u = Float64.(a.state.ps), Float64.(a.state.qc), Float64.(a.state.u)
    function loss(ps,qc,u)
        w = physical_window(a,obs,ps,qc,u)
        first(objective_gradient(w,w.background))
    end
    @test loss(ps,qc,u) == v.cost
    for (x,grad) in ((ps,v.dps),(qc,v.dqc),(u,v.du))
        direction = x .* reshape(sin.(1:length(x)),size(x))
        h = x === u ? 1e-6 : 1e-4
        x .+= h .* direction
        plus = loss(ps,qc,u)
        x .-= (2*h) .* direction
        minus = loss(ps,qc,u)
        x .+= h .* direction
        @test (plus-minus)/(2*h) ≈ sum(direction.*grad) rtol=2e-4 atol=1e-4
        @test maximum(abs,grad) > 0
    end
end

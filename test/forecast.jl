using Test
include("../ji/CloudForecast.jl")
using .CloudForecast

@testset "Geodesic cloud transport" begin
    c = 2562
    neighbor = repeat(reshape(Int32[mod1(i-1,c) for i in 1:c],1,c),6,1)
    rate = zeros(Float32,6,c,3)
    rate[1,:,:] .= 0.001f0
    x = fill(0.6f0,c,3)
    y = similar(x)
    step!(y,x,neighbor,rate,500f0)
    @test y == x
    x .= 0
    x[1,:] .= 1
    step!(y,x,neighbor,rate,500f0)
    @test isapprox(sum(y), sum(x))
    @test y[2,1] ≈ 0.5
    @test all(v -> 0<=v<=1, y)
    @test all(h -> sum(coefficients(h)) ≈ 1, 0:3:48)
end

@testset "Column thermodynamics" begin
    @test saturation(273.15,1e5) ≈ 0.00381 atol=1e-5
    @test exner(101325,0,1) ≈ 1/(1+287.06/1003.5)
    @test opacity(0.04) ≈ 1-exp(-1)
    @test opacity(0) == 0
end

if !isempty(ARGS)
    @testset "Real initialization" begin
        a=read_analysis(joinpath(ARGS[1],"initial.dat"))
        s=a.state
        original=deepcopy(s)
        adjust_cloud!(a,0.35)
        @test s.q+s.qc ≈ original.q+original.qc
        @test s.q != original.q
        @test all(isfinite, s.θ)
        @test maximum(abs.(s.θ-original.θ).* [exner(s.ps[i],a.grid.σ[k],a.grid.σ[k+1])
            for i in eachindex(s.ps), k in axes(s.q,2)]) <= 0.2001
        @test forecast(a,6) == forecast(a,6)
        @test_throws ErrorException forecast(a,1)
    end
end

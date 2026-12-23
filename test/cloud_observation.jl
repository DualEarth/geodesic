using Test, CUDA
include("../ji/SigmaDynamics.jl")
include("../ji/Atmosphere.jl")
using .Atmosphere
CUDA.allowscalar(false)

function columns()
    n = 2562
    σ = [0.0,0.35,0.68,0.9,1.0]
    m = (;σ,ds=diff(σ),area=ones(n))
    z = zeros(n,4)
    s = (;ps=fill(100000.,n),θ=copy(z),q=copy(z),qc=copy(z),
          cover=copy(z),cumulus=copy(z),deck=zeros(n))
    for i in 1:n,k in 1:4
        temp = (217.,255.,273.,290.)[k]
        s.θ[i,k] = temp/Atmosphere.Π(m,s.ps[i],k)
        qs,_ = SigmaDynamics.cloud_saturation(temp,s.ps[i]*Atmosphere.mid(m,k))
        s.q[i,k] = qs*0.96
        if i == 2
            s.q[i,k] = qs*1.4
            s.qc[i,k] = 2e-4
        elseif i > 2
            s.qc[i,k] = (k==1 ? 0.2 : 1.2)*1e-6
            s.cumulus[i,k] = 3e-7
            s.cover[i,k] = 0.12
            s.deck[i] = 0.003
        end
    end
    m,s
end

@testset "Layer-to-column observation and pullback" begin
    m,s = columns()
    gpu = map(CuArray,s)
    obs = fill(-1.,length(m.area))
    obs[3] = 0.1
    @test Atmosphere.overlap(0.4,0.,Val(:adjacent)) ≈ 0.4
    @test Atmosphere.overlap(0.4,0.5,Val(:adjacent)) < 0.4
    @test Atmosphere.overlap(0.4,0.5,Val(:random)) == 0.4
    @test_throws ArgumentError cloud_operator(m,s;method=:unknown)
    for method in Atmosphere.cloud_methods
        cpu_op = cloud_operator(m,s;method,gpu=false)
        op = cloud_operator(m,s;method)
        y = Array(cloud_image!(op,gpu))
        @test all(v -> 0 <= v <= 1,y)
        @test y[1] < 2e-5 && y[2] > 0.999
        @test isapprox(y,cloud_image!(cpu_op,s);atol=1e-10,rtol=1e-12)
        @test_throws ErrorException cloud_loss!(op,m,gpu,fill(-1.,length(obs)))
        @test_throws ArgumentError cloud_loss!(op,m,gpu,fill(NaN,length(obs)))
        res = cloud_loss!(op,m,gpu,obs)
        @test res.cost ≈ (y[3]-obs[3])^2/2
        @test res.mae ≈ abs(y[3]-obs[3])
        for (name,δ) in pairs((;ps=0.05,θ=1e-4,q=1e-9,qc=1e-10,cover=1e-5,cumulus=1e-11,deck=1e-7))
            field = s[name]
            idx = ndims(field)==1 ? 3 : CartesianIndex(3,3)
            ad = Array(res.seed[name])
            @test all(isfinite,ad)
            @test all(iszero,ad[obs .< 0,:])
            original = field[idx]
            field[idx] = original + δ
            plus = cloud_loss!(cpu_op,m,s,obs;gradient=false).cost
            field[idx] = original - δ
            minus = cloud_loss!(cpu_op,m,s,obs;gradient=false).cost
            field[idx] = original
            @test isapprox(ad[idx],(plus-minus)/(2δ);rtol=2e-5,atol=1e-9)
        end
        println(method," clear/overcast/mixed ",y[1:3])
    end
end

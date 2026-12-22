include("sigma_parity.jl")
include("../ji/CloudForecast.jl")
include("../ji/SigmaAdjoint.jl")
include("../ji/SigmaWindow.jl")
using .SigmaWindow

function check_window(m,s,path)
    read_obs(h) = read!(path*".$(h)h", Vector{Float32}(undef,length(s.ps)))
    obs = read_obs(3)
    dt,steps = 675.0,16
    original = integrate(m,s,steps,dt)
    score = image_loss(m,last(original),obs)
    println("3 h before fit ",(score.cost,score.mae))
    bar = window_gradient(m,original,dt,obs)
    @test all(x -> all(isfinite,x), bar)
    if get(m,:condensation,false)
        candidate = redistribute_vapor(m,s,bar,0.02)
        @test (candidate.q + candidate.qc) * m.ds ≈ (s.q + s.qc) * m.ds
        @test candidate.θ == s.θ
        @test sum((candidate.q - s.q) .* bar.q) < 0
    else
        candidate = increment(m,s,bar,0.02)
        @test candidate.q .+ candidate.qc ≈ s.q .+ s.qc
    end
    @test minimum(candidate.qc)>=0
    @test minimum(candidate.q)>=0
    trial = integrate(m,candidate,steps,dt)
    updated = image_loss(m,last(trial),obs)
    println("3 h after rerun ",(updated.cost,updated.mae))
    @test updated.cost < score.cost
    heldout = read_obs(6)
    for (name,track) in (("background",original),("corrected",trial))
        future=last(integrate(m,last(track),steps,dt))
        println("6 h ",name," MAE ",image_loss(m,future,heldout).mae,
                " minimum condensate ", minimum(future.qc))
        @test minimum(future.qc)>=-1e-12
        @test minimum(future.q)>=-1e-12
    end
end
@testset "Real three-hour atmospheric adjoint and rerun" begin
    check_window(merge(m,(donor=true,)),s,only(ARGS))
    check_window(merge(m,(donor=true,condensation=true)),s,only(ARGS))
end

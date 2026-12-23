using Test, CUDA
include("../ji/CloudForecast.jl")
include("../ji/SigmaDynamics.jl")
include("../ji/SigmaAdjoint.jl")
include("../ji/SigmaWindow.jl")
include("../ji/Atmosphere.jl")
include("../ji/GPUWindow.jl")
using .Atmosphere
CUDA.allowscalar(false)

function exercise(dir;convection=false,exchange=false,donor=true)
    m,s = SigmaDynamics.read_sigma(joinpath(dir,"sigma.dat"))
    memory = "--memory" in ARGS
    memory && (s = read_memory(joinpath(dir,"sigma.memory"),s))
    g = read_geometry(joinpath(dir,"sigma.geometry"),m)
    n = round(Int,sqrt((length(s.ps)-2)/10))
    scan(h) = read!(joinpath(dir,"truth-$h.f32"),Vector{Float32}(undef,length(m.area)))
    boundary = convection !== false || exchange ? read_boundary(joinpath(dir,"sigma.boundary"),m;ps=s.ps) : nothing
    model = build(m,10800.0/n;gpu=true,donor,closure=g,moist=true,dry=true,convection,boundary,exchange,memory)
    obs = scan(3)
    history = checkpoints(model,s,n)
    CUDA.synchronize()
    terminal = last(history)
    before = GPUWindow.observation(m,terminal,obs)
    check = map(Array,terminal)
    memory && (check.qc .+= check.cumulus)
    ref = SigmaWindow.image_loss(m,check,obs)
    @test before.cost ≈ ref.cost
    @test before.mae ≈ ref.mae
    @test Array(before.seed.qc) ≈ ref.seed.qc
    @test Array(before.seed.ps) ≈ ref.seed.ps
    println("3 h before ",before.mae)
    gradient = map(Array,pullback!(model,history,before.seed))
    @test all(a -> all(isfinite,a), gradient)
    println("peak gradient ",map(a -> maximum(abs,a),gradient))
    # A single control avoids changing many active limiter branches at once.
    idx = argmax(abs.(s.q .* gradient.q))
    function objective(δ)
        control = deepcopy(s)
        control.q[idx] += δ
        GPUWindow.evaluate!(model,m,control,obs,n).cost
    end
    h = min(1e-9,s.q[idx]*1e-5)
    fd = (objective(h)-objective(-h))/(2h)
    println("3 h vapor derivative ",idx," finite ",fd," adjoint ",gradient.q[idx])
    @test isapprox(fd,gradient.q[idx],rtol=5e-3,atol=1e-7)
    times = Float64[]
    for _ in 1:3
        push!(times, @elapsed begin
            load_state!(model,s)
            forward!(model)
            CUDA.synchronize()
        end)
        load_state!(model,s)
        forward!(model)
        CUDA.synchronize()
        push!(times, @elapsed begin
            backward!(model,before.seed)
            CUDA.synchronize()
        end)
    end
    println("compiled forward and backward seconds ",times)
    elapsed = @elapsed begin
        track = checkpoints(model,s,n)
        CUDA.synchronize()
    end
    reverse_seconds = @elapsed begin
        second = map(Array,pullback!(model,track,before.seed))
    end
    @test all(k->isapprox(gradient[k],second[k],rtol=1e-8),keys(s))
    println("repeated 3 h forward ",elapsed," reverse ",reverse_seconds)
    adjusted,stats = GPUWindow.fit(m,s,obs,g;convection,boundary,exchange,donor)
    @test stats[2] <= stats[1]
    @test adjusted.q*m.ds ≈ s.q*m.ds
    println("3 h correction ",stats)
    heldout = scan(6)
    for state in (s,adjusted)
        future = GPUWindow.evaluate!(model,m,state,heldout,2n)
        println("6 h withheld ",future.mae)
        @test isfinite(future.cost)
    end
end
@testset "CUDA 3 h analysis and withheld 6 h forecast" exercise(first(ARGS);
    convection="--deep" in ARGS ? :deep : "--shallow" in ARGS,exchange="--surface" in ARGS,donor=!("--centered" in ARGS))

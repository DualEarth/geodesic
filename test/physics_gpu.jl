using Test, CUDA
include("../ji/SigmaDynamics.jl")
include("../ji/Atmosphere.jl")
using .Atmosphere
CUDA.allowscalar(false)
path = first(ARGS)
m,s,_,_ = SigmaDynamics.read_sigma(path;reference=true)
g = read_geometry(path*".geometry",m)

function direction(a)
    reshape(sin.((1:length(a)).*0.013),size(a))
end

function test_operator(s, gpu, cpu, suffix, names)
    load_state!(gpu,s)
    load_state!(cpu,s)
    fields(model) = begin
        out = map(Array,forward!(model))
        isnothing(model.rain) ? out : (;out...,rain=Array(model.rain.value))
    end
    x,y = fields(gpu),fields(cpu)
    deep = suffix == ".deep" ? read!(path*".deep-active",Vector{UInt8}(undef,length(s.ps))) .== 1 : nothing
    if !isnothing(deep)
        @test count(deep) > 0
        @test maximum(abs.((x.u-s.u)*m.ds)) < 1e-11
    end
    for key in keys(x)
        @test isapprox(x[key],y[key],rtol=1e-9)
    end
    if !isnothing(suffix)
        open(path*suffix) do io
            for key in names
                ref = read!(io,similar(x[key]))
                diff = abs.(x[key] - ref)
                println(key," JS max abs error ",findmax(diff)," cells over 1e-10 ",count(>(1e-10),diff))
                @test isapprox(x[key],ref,rtol=1e-9)
                if !isnothing(deep) && key != :u
                    @test maximum(diff[deep,:]) < 1e-10
                end
            end
            @test eof(io)
        end
    end
    if haskey(x,:rain)
        budget = ((x.q + x.qc) - (s.q+s.qc))*m.ds .* s.ps ./ 9.806 .+ x.rain
        @test minimum(x.rain) >= 0
        @test maximum(abs.(budget)) < 1e-9
        @test minimum(x.qc) >= -1e-12
    end
    weights = (ps=0.,θ=1e-4,u=0.001,q=1.,qc=1.,rain=0.01)
    seeds = map(k -> weights[k].*direction(x[k]),keys(x))
    seed = NamedTuple{keys(x)}(seeds)
    bar = map(Array,backward!(gpu,NamedTuple{keys(s)}(seed);rain=get(seed,:rain,nothing)))
    function loss(a)
        load_state!(cpu,a)
        values = fields(cpu)
        sum(sum((values[k] .- y[k]).*seed[k]) for k in keys(seed))
    end
    for key in keys(s)
        v = direction(s[key])
        if !isnothing(deep) && key != :u
            v .*= deep
        end
        h = (ps=1e-3, θ=1e-6, u=1e-6, q=1e-11, qc=1e-11)[key]
        a,b = deepcopy(s),deepcopy(s)
        a[key] .+= h.*v
        b[key] .-= h.*v
        fd = (loss(a)-loss(b))/(2h)
        ad = sum(bar[key].*v)
        println(key," adjoint ",ad," finite ",fd)
        @test isapprox(fd,ad,rtol=1e-4,atol=1e-9)
    end
end

function models(;opts...)
    pair(gpu) = build(m,300.0;gpu,dynamics=false,closure=g,opts...)
    pair(true),pair(false)
end

selected(name) = length(ARGS)==1 || name in ARGS[2:end]
if selected("stable")
    @testset "Dissipative closures" test_operator(s,models()...,".stable",(:θ,:u,:q,:qc))
end
if selected("moist")
    @testset "Mixed-phase cloud and precipitation" test_operator(s,models(stabilize=false,moist=true,finish=false)...,".wet",(:θ,:q,:qc,:rain))
    @testset "Complete moisture adjustment without boundary forcing" test_operator(s,models(stabilize=false,moist=true)...,".adjust",(:θ,:q,:qc,:rain))
end
if selected("dry")
    @testset "Dry adjustment" test_operator(s,models(stabilize=false,dry=true)...,".dry",(:θ,:q,:qc))
end
if selected("shallow")
    b = read_boundary(path*".boundary",m)
    @testset "Shallow convection" test_operator(s,models(stabilize=false,moist=true,finish=false,
        convection=true,boundary=b)...,".shallow",(:θ,:q,:qc,:rain))
end
if selected("deep")
    b = read_boundary(path*".boundary",m)
    @testset "Deep convection and momentum" test_operator(s,models(stabilize=false,moist=true,
        convection=:deep,boundary=b)...,".deep",(:θ,:u,:q,:qc,:rain))
end
if selected("memory")
    @testset "Cumulus memory and subcloud temperature" begin
        b = read_boundary(path*".boundary",m)
        initial = (;s...,cover=zero(s.q),cumulus=zero(s.q),previous=zero(s.q))
        cpu = build(m,300.0;gpu=false,dynamics=false,closure=g,stabilize=false,moist=true,
                    convection=:deep,boundary=b,memory=true)
        load_state!(cpu,initial)
        output = forward!(cpu)
        open(path*".memory") do io
            for key in (:cover,:cumulus,:previous)
                ref = read!(io,similar(s.q))
                println(key," JS max abs error ",findmax(abs.(output[key]-ref)))
                @test isapprox(output[key],ref,rtol=1e-9)
            end
            @test eof(io)
        end
    end
end

include("ji/SigmaDynamics.jl")
include("ji/Atmosphere.jl")
using .Atmosphere, CUDA
CUDA.allowscalar(false)

function forecast_case(dir; convection=false, exchange=false, donor=true, steps_per_interval=nothing)
    m,s = SigmaDynamics.read_sigma(joinpath(dir,"sigma.dat"))
    memory = "--memory" in ARGS
    memory && (s = read_memory(joinpath(dir,"sigma.memory"),s))
    g = read_geometry(joinpath(dir,"sigma.geometry"),m)
    c = length(m.area)
    n = round(Int,sqrt((c-2)/10))
    steps = isnothing(steps_per_interval) ? n : steps_per_interval
    dt = 10800.0/steps
    boundary = convection !== false || exchange ? read_boundary(joinpath(dir,"sigma.boundary"),m;ps=s.ps) : nothing
    model = build(m,dt;gpu=true,donor,closure=g,moist=true,dry=true,convection,boundary,exchange,memory)
    readfield(name) = read!(joinpath(dir,name*".f32"),Vector{Float32}(undef,c))
    persistence = readfield("truth-0")
    load_state!(model,s)
    forward!(model)
    CUDA.synchronize()
    tag = (convection === :deep ? "deep" : convection ? "shallow" : "stratiform") *
          (exchange ? "-surface" : "") * (memory ? "-memory" : "") * (donor ? "-donor" : "-centered")
    rows = NamedTuple[]
    elapsed = 0.0
    println(dir," N=",n," dt=",dt," ",tag)
    for h in 3:3:48
        elapsed += @elapsed begin
            for j in 1:steps
                load_state!(model,forward!(model))
            end
            CUDA.synchronize()
        end
        y = values_of(model.output)
        wind = maximum(abs,y.u)
        ps = Array(y.ps)
        all(a->all(isfinite,a),y) && minimum(ps)>20000 && maximum(ps)<120000 &&
            wind < 300 && minimum(y.qc) >= 0 && minimum(y.q) >= 0 || error("Unstable at $h h, wind $wind")
        isfile(joinpath(dir,"truth-$h.f32")) || continue
        obs = readfield("truth-$h")
        cloud = Array(y.qc)
        memory && (cloud .+= Array(y.cumulus))
        path = cloud*m.ds .* ps ./ 9.806
        opacity(w) = -expm1(-max(w,0.0)/0.04)
        julia = opacity.(path)
        js = opacity.(readfield("cloud-$h"))
        valid = (obs .>= 0) .& (persistence .>= 0)
        any(valid) || error("No common GOES cells at $h hours")
        weights = m.area[valid]
        weights ./= sum(weights)
        for (method,f) in (("julia",julia),("js",js),("persistence",persistence))
            d = Float64.(f[valid]) .- obs[valid]
            all(isfinite,d) || error("Invalid $method forecast at $h hours")
            push!(rows,(;hours=h,model=method,cells=length(d),mae=sum(weights.*abs.(d)),
                rmse=sqrt(sum(weights.*d.^2)),bias=sum(weights.*d)))
        end
        println(h," h MAE ",map(r->r.mae,last(rows,3))," max wind ",wind)
    end
    println("CUDA 48 h forward seconds ",elapsed)
    isempty(rows) && error("No withheld scans for $dir")
    open(joinpath(dir,"atmosphere-$tag.csv"),"w") do io
        println(io,join(keys(first(rows)),","))
        foreach(row->println(io,join(values(row),",")),rows)
    end
    rows
end

dirs = filter(x -> !startswith(x,"--"),ARGS)
isempty(dirs) && error("Supply one or more directories prepared by test/forecast_fixture.mjs")
scores = mapreduce(vcat,dirs) do dir
    forecast_case(dir;convection="--deep" in ARGS ? :deep : "--shallow" in ARGS,
                  exchange="--surface" in ARGS,donor=!("--centered" in ARGS))
end
for model in ("julia","js","persistence"), lead in (0,48)
    rows = filter(r->r.model==model && (lead==0 || r.hours==lead),scores)
    isempty(rows) && continue
    println(model,lead==0 ? " all" : " +48 h"," pairs ",length(rows),
            " mean MAE ",sum(r->r.mae,rows)/length(rows)," mean bias ",sum(r->r.bias,rows)/length(rows))
end

# Use forecast cases preprocessed by scripts/forecast/bridge.mjs --verify.
include("ji/CloudForecast.jl")
include("ji/Assimilation.jl")
using .CloudForecast, .Assimilation

function compare_window(dir)
    a=read_analysis(joinpath(dir,"initial.dat"))
    c=length(a.observed)
    mask(h)=read!(joinpath(dir,"verify-$h.f32"),Vector{Float32}(undef,c))
    obs=hcat(a.observed,mask(3),mask(6))
    result=solve(Window(a,obs))
    analysis=Float32.(result.estimates[:,end])
    latest=obs[:,end]
    analysis[latest .< 0] .= -1
    estimate=forecast(Analysis(a.grid,a.state,analysis,a.prior),48)
    direct=forecast(Analysis(a.grid,a.state,latest,a.prior),48)
    # Both start at +6 h with identical winds and trailing mean.
    println("Fit at +6 h ",first(result.trace).mae, " to ",last(result.trace).mae)
    rows=String[]
    for h in 3:3:48
        isfile(joinpath(dir,"verify-$(h+6).f32")) || continue
        observed=mask(h+6)
        valid=(latest .>=0) .& (observed .>=0)
        w=Float64.(a.grid.area[valid])
        w ./= sum(w)
        mae(x)=sum(w .* abs.(observed[valid]-x[valid]))
        p=h÷3+1
        push!(rows,join((h,mae(latest),mae(direct[:,p]),mae(estimate[:,p])),","))
    end
    isempty(rows) && error("No scans after the analysis window")
    open(joinpath(dir,"window-skill.csv"),"w") do io
        println(io,"lead_hours,persistence_mae,direct_mae,smoothed_mae")
        foreach(row -> println(io,row), rows)
    end
    foreach(println,rows)
end
foreach(compare_window,ARGS)

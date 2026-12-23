# Run bridge.mjs --verify first. Verification targets never enter the forecast.
include("ji/CloudForecast.jl")
using .CloudForecast
const gpu = "--gpu" in ARGS
gpu && include("ji/CloudCUDA.jl")

function predict(dir,hours)
    original = read_analysis(joinpath(dir,"initial.dat"))
    a = original
    if isfile(joinpath(dir,"smoothed.f32"))
        mask = read!(joinpath(dir,"smoothed.f32"),similar(a.observed))
        a = Analysis(a.grid,a.state,mask,a.prior)
        write(joinpath(dir,"direct.f32"),forecast(original,hours))
    end
    cpu = forecast(a,hours)
    t = minimum([@elapsed(forecast(a,hours)) for _ in 1:5])
    println(basename(dir), " Julia CPU ",round(1000*t,digits=2)," ms")
    prediction = cpu
    if gpu
        prediction = CloudCUDA.forecast_gpu(a,hours)
        err = maximum(abs.(prediction .- cpu))
        err < 1e-4 || error("CPU/GPU mismatch $err")
        elapsed = minimum([@elapsed(CloudCUDA.forecast_gpu(a,hours)) for _ in 1:5])
        println("Julia GPU ",round(1000*elapsed,digits=2)," ms. Max difference ",err)
    end
    if a !== original
        write(joinpath(dir,"smoother-forecast.f32"),prediction)
        prediction = gpu ? CloudCUDA.forecast_gpu(original,hours) : forecast(original,hours)
    end
    write(joinpath(dir,"fraction.f32"),prediction)
    original,prediction
end

function verify(dir, a, prediction)
    n = length(a.observed)
    function field(name)
        path = joinpath(dir,name)
        filesize(path) == 4*n || error("Wrong field size")
        read!(path,Vector{Float32}(undef,n))
    end
    rows = String[]
    free_path = joinpath(dir,"julia-free.f32")
    atmosphere = if isfile(free_path)
        filesize(free_path)==16*4*n || error("Expected 16 Julia atmospheric forecasts")
        read!(free_path,Matrix{Float32}(undef,n,16))
    end
    direct = isfile(joinpath(dir,"direct.f32")) ? read!(joinpath(dir,"direct.f32"),similar(prediction)) : prediction
    smoothed = isfile(joinpath(dir,"smoother-forecast.f32")) ? read!(joinpath(dir,"smoother-forecast.f32"),similar(prediction)) : prediction
    for h in 3:3:min(48,3*(size(prediction,2)-1))
        isfile(joinpath(dir,"verify-$h.f32")) || continue
        truth = field("verify-$h.f32")
        valid = (truth .>= 0) .& (a.observed .>= 0)
        w = Float64.(a.grid.area[valid])
        isempty(w) && error("No covered cells")
        w ./= sum(w)
        js = opacity.(field("cloud-$h.f32"))
        fc = prediction[:,h÷3+1]
        keep = exp(-h/42)
        stationary = keep .* a.observed .+ (1-keep) .* a.prior
        methods = (("persistence",a.observed), ("prior",a.prior), ("stationary",stationary), ("js",js),
                   ("direct",direct[:,h÷3+1]), ("smoothed",smoothed[:,h÷3+1]), ("julia",fc))
        if !isnothing(atmosphere)
            methods = (methods...,("atmosphere",atmosphere[:,h÷3]))
        end
        for (model,p) in methods
            diff = p[valid] .- truth[valid]
            all(isfinite,diff) || error("Invalid $model at $h hours")
            mae = sum(w .* abs.(diff))
            rmse = sqrt(sum(w .* diff.^2))
            bias = sum(w .* diff)
            hit = sum(w .* ((p[valid] .>= 0.5) .& (truth[valid] .>= 0.5)))
            unionarea = sum(w .* ((p[valid] .>= 0.5) .| (truth[valid] .>= 0.5)))
            push!(rows,join((basename(dir),h,model,length(w),mae,rmse,bias,hit/unionarea),","))
        end
    end
    isempty(rows) && error("No held-out scans found")
    open(joinpath(dir,"scores.csv"),"w") do io
        println(io,"run,hours,model,cells,mae,rmse,bias,csi")
        foreach(row -> println(io,row),rows)
    end
    for model in ("persistence","prior","stationary","js","direct","smoothed","julia","atmosphere")
        subset = filter(r -> split(r,',')[3]==model,rows)
        isempty(subset) && continue
        println("  ",model," mean MAE ",round(sum(parse(Float64,split(r,',')[5]) for r in subset)/length(subset),digits=5))
    end
end

for dir in filter(x -> !startswith(x,"--"),ARGS)
    hours = maximum(parse(Int,match(r"^cloud-(\d+)\.f32$",f).captures[1]) for f in readdir(dir) if occursin(r"^cloud-\d+\.f32$",f))
    analysis, prediction = if "--verify" in ARGS && isfile(joinpath(dir,"fraction.f32"))
        a = read_analysis(joinpath(dir,"initial.dat"))
        saved = read!(joinpath(dir,"fraction.f32"),Matrix{Float32}(undef,length(a.observed),hours÷3+1))
        a,saved
    else
        predict(dir,hours)
    end
    "--verify" in ARGS && verify(dir,analysis,prediction)
end

# Forecast first, run --verify in a separate process after all forecasts finish.
include("ji/SigmaDynamics.jl")
include("ji/Atmosphere.jl")
using .Atmosphere, CUDA, LinearAlgebra
CUDA.allowscalar(false)

function read32(path)
    n,r = divrem(filesize(path),4)
    r == 0 || error("Invalid length $path")
    read!(path,Vector{Float32}(undef,n))
end

function js_layers(dir,h,c,k)
    field(name) = CuArray(Float64.(read32(joinpath(dir,"$name-$h.f32"))))
    function memory(name)
        a = field("layer-"*name)
        count,extra = divrem(length(a),c)
        extra == 0 && count <= k || error("Invalid cumulus memory")
        b = CUDA.zeros(Float64,c,k)
        @views b[:,end-count+1:end] .= reshape(a,c,count)
        b
    end
    cover = memory("cumulusCover")
    (;ps=field("layer-pi"),θ=reshape(field("layer-theta"),c,k),
      q=reshape(field("layer-q"),c,k),qc=reshape(field("layer-qc"),c,k),
      cover,cumulus=cover.*memory("cumulusWater"),deck=field("cloudDeck"))
end

function regions(dir,m)
    field(x) = read32(joinpath(dir,x*".f32"))
    land = field("land") .> 0.5
    lat,lon = field("latitude"),mod.(field("longitude").+180,360).-180
    pacific = .!land .& (-30 .<= lat .<= -10) .& (-95 .<= lon .<= -75)
    masks = (;global_grid=trues(length(land)),land,water=.!land,pacific)
    weights = map(masks) do mask
        a = m.area .* mask
        a ./ sum(a)
    end
    keys(masks), CuArray(hcat(values(weights)...))
end

# Accumulate every step on the device to capture condensation and removal
# within an interval, even when the endpoint inventories happen to match.
function accumulate!(acc,model)
    b = model.budget
    previous = b.initial
    @views for (j,stage) in enumerate(Base.tail(values(b)))
        for (i,name) in enumerate((:vapor,:cloud,:enthalpy))
            acc[:,3*(j-1)+i] .+= stage[name].value .- previous[name].value
        end
        previous = stage
    end
    @views acc[:,end-4] .+= b.convection.transfer.value
    @views acc[:,end-3] .+= b.balance.clip.value
    @views acc[:,end-2] .+= model.evaporation.value
    @views acc[:,end-1] .+= model.rain.value
    @views acc[:,end] .+= model.sensible.value
end

function budget_rows(io,acc,model,groups,weights,t0,t1)
    data = Array(transpose(weights)*acc)
    all(isfinite,data) || error("Nonfinite inventory")
    for (i,name) in enumerate(groups)
        for (j,stage) in enumerate(Base.tail(keys(model.budget)))
            dq,dc,dh = data[i,3*j-2:3*j]
            e = stage===:surface ? data[i,end-2] : 0.0
            p = stage===:precipitation ? data[i,end-1] : 0.0
            sh = stage===:surface ? data[i,end] : 0.0
            # Water in the convective rain stream moves between these stages.
            transfer = (stage===:convection ? 1 : stage===:precipitation ? -1 : 0)*data[i,end-4]
            clip = stage===:balance ? data[i,end-3] : 0.0
            println(io,join((t0,t1,name,stage,dq,dc,dh,e,p,sh,transfer,clip,
                dq+dc-e+p+transfer,dh-sh-Atmosphere.lv*e),","))
        end
    end
end

function profiles(io,t,groups,weights,y)
    all(a->all(isfinite,a),y) && minimum(y.qc)>=0 && minimum(y.q)>=0 &&
        minimum(y.ps)>20000 && maximum(y.ps)<120000 && maximum(abs,y.u)<300 ||
        error("Unstable Julia forecast at $t s")
    fields = (y.θ,y.q,y.qc,y.cover,y.cumulus)
    a = map(x -> Array(transpose(weights)*x),fields)
    for (i,group) in enumerate(groups), k in axes(y.q,2)
        println(io,join((t,group,k,map(x->x[i,k],a)...),","))
    end
end

function images(dir,h,m,ops,x,ds,empty_cloud,empty_deck)
    c,k = size(x.q)
    js = js_layers(dir,h,c,k)
    if h == 0
        for name in (:ps,:θ,:q,:qc,:cover,:cumulus)
            isapprox(js[name],x[name];atol=1e-11,rtol=1e-10) || error("Unmatched cutoff $name")
        end
    end
    save(name,image) = begin
        all(isfinite,image) && minimum(image)>=-1e-9 && maximum(image)<=1+1e-9 ||
            error("Invalid cloud fraction in $name at $h")
        write(joinpath(dir,"image-$name-$h.f32"),Array(Float32.(image)))
    end
    for (engine,state) in ((:julia,(;x...,deck=empty_deck)),(:js,js))
        resolved = (;state...,cover=empty_cloud,cumulus=empty_cloud,deck=empty_deck)
        shared = (;state...,deck=empty_deck)
        # Exact reference proxy from the historical verification script.
        path = ((state.qc .+ state.cumulus)*ds).*state.ps./9.806
        if engine===:js
            ref = CuArray(read32(joinpath(dir,"cloud-$h.f32")))
            maximum(abs.(path.+state.deck.-ref)) < 1e-5 || error("WebGPU cloud path mismatch")
            path = Float64.(ref)
        end
        save("$(engine)_legacy",-expm1.(-max.(0.0,path)./0.04))
        for (method,op) in pairs(ops)
            save("$(engine)_$(method)_resolved",cloud_image!(op,resolved))
            save("$(engine)_$(method)_shared",cloud_image!(op,shared))
            engine===:js && save("js_$(method)_deck",cloud_image!(op,state))
        end
    end
end

function benchmark(dir)
    m,s = SigmaDynamics.read_sigma(joinpath(dir,"sigma.dat"))
    s = read_memory(joinpath(dir,"sigma.memory"),s)
    c,k = size(s.q)
    n = round(Int,sqrt((c-2)/10))
    dt = 10800.0/n
    g = read_geometry(joinpath(dir,"sigma.geometry"),m)
    b = read_boundary(joinpath(dir,"sigma.boundary"),m;ps=s.ps)
    model = build(m,dt;gpu=true,closure=g,moist=true,dry=true,convection=:deep,
                  exchange=true,boundary=b,memory=true,budget=true)
    groups,weights = regions(dir,m)
    # Sample actual columns as well as area-weighted mean profiles.
    lat = read32(joinpath(dir,"latitude.f32"))
    lon = read32(joinpath(dir,"longitude.f32"))
    points = [(-20,-85),(15,-50),(38,-95)]
    ids = [argmin((lat.-a).^2 .+ (mod.(lon.-b.+180,360).-180).^2) for (a,b) in points]
    selected = zeros(c,length(ids))
    for (j,i) in enumerate(ids)
        selected[i,j] = 1
    end
    profile_groups = (groups...,map(i -> "cell_$i",ids)...)
    profile_weights = hcat(weights,CuArray(selected))
    acc = CUDA.zeros(Float64,c,3*length(model.budget)+2)
    ds = CuArray(m.ds)
    empty_cloud,empty_deck = CUDA.zeros(Float64,c,k),CUDA.zeros(Float64,c)
    ops = NamedTuple{Atmosphere.cloud_methods}(map(Atmosphere.cloud_methods) do method
        cloud_operator(m,(;s...,deck=empty_deck);method)
    end)
    load_state!(model,s)
    forward!(model)
    accumulate!(acc,model)
    fill!(acc,0.)
    load_state!(model,s)
    CUDA.synchronize()
    println(dir," warmed N=",n," dt=",dt," s")
    flush(stdout)
    open(joinpath(dir,"profiles.csv"),"w") do prof
        open(joinpath(dir,"budget.csv"),"w") do io
            println(io,"start_s,end_s,region,stage,delta_vapor,delta_cloud,delta_enthalpy,evaporation,rain,sensible,into_rain_stream,clipped_water,water_residual,enthalpy_residual")
            println(prof,"seconds,region,level,theta,vapor,condensate,cover,cumulus")
            initial = values_of(model.input)
            profiles(prof,0,profile_groups,profile_weights,initial)
            images(dir,0,m,ops,initial,ds,empty_cloud,empty_deck)
            elapsed = 0.0
            start = 0.0
            for h in 3:3:48
                CUDA.synchronize()
                elapsed += @elapsed begin
                    for j in 1:n
                        y = forward!(model)
                        accumulate!(acc,model)
                        load_state!(model,y)
                        if h==3 && j==1
                            budget_rows(io,acc,model,groups,weights,0.,dt)
                            profiles(prof,dt,profile_groups,profile_weights,y)
                            fill!(acc,0.)
                            start = dt
                        end
                    end
                    CUDA.synchronize()
                end
                y = values_of(model.input)
                budget_rows(io,acc,model,groups,weights,start,3600*h)
                start = 3600*h
                fill!(acc,0.)
                profiles(prof,start,profile_groups,profile_weights,y)
                images(dir,h,m,ops,y,ds,empty_cloud,empty_deck)
                println("+",h," h total CUDA integration and budgets ",round(elapsed,digits=3)," s")
                flush(stdout)
            end
        end
    end
end

# Verification is a separate process. Never load future masks during forecasts.
function verify(dir; window=nothing)
    m,_ = SigmaDynamics.read_sigma(joinpath(dir,"sigma.dat"))
    groups,weights = regions(dir,m)
    field(name) = CuArray(Float64.(read32(joinpath(dir,"$name.f32"))))
    first = field("goes")
    names = ["julia_legacy","js_legacy"]
    for method in Atmosphere.cloud_methods, variant in ("resolved","shared","deck"), engine in ("julia","js")
        engine=="julia" && variant=="deck" && continue
        push!(names,"$(engine)_$(method)_$variant")
    end
    dest = isnothing(window) ? dir : joinpath(dir,"window-"*window)
    if !isnothing(window)
        names = ["zero","corrected"]
    end
    open(joinpath(dest,"cloud-scores.csv"),"w") do io
        println(io,"lead_hours,region,model,cells,observed,predicted,mae,bias,rmse,csi,spatial_correlation")
        for h in (isnothing(window) ? 0 : 3):3:48
            t = h==0 ? first : field("verify-$h")
            mask = (t .>= 0) .& (first .>= 0)
            w = weights .* mask
            count = vec(Array(sum(w .> 0;dims=1)))
            minimum(count) > 0 || error("Empty verification region")
            w ./= sum(w;dims=1)
            for name in (names...,"persistence")
                image = isnothing(window) ? "image-$name-$h" : joinpath("window-"*window,"$name-$h")
                x = name=="persistence" ? first : field(image)
                err = x .- t
                cloudy = (x .>= 0.5) .& (t .>= 0.5)
                either = (x .>= 0.5) .| (t .>= 0.5)
                moments = hcat(t,x,abs.(err),err,err.^2,Float64.(cloudy),Float64.(either),
                               x.^2,t.^2,x.*t)
                sums = Array(transpose(w)*moments)
                all(isfinite,sums) || error("Invalid field $name")
                for (i,region) in enumerate(groups)
                    a,b,mae,bias,mse,both,anycloud,xx,tt,xt = sums[i,:]
                    var = max(0.,xx-b*b)*max(0.,tt-a*a)
                    cor = var>1e-24 ? (xt-a*b)/sqrt(var) : ""
                    csi = anycloud>0 ? both/anycloud : ""
                    println(io,join((h,region,name,count[i],a,b,mae,bias,sqrt(mse),csi,cor),","))
                end
            end
        end
    end
end

windows = [split(arg,'=')[2] for arg in ARGS if startswith(arg,"--window=")]
window = isempty(windows) ? nothing : only(windows)
isnothing(window) || Symbol(window) in Atmosphere.cloud_methods || error("Invalid operator")
for dir in filter(a -> !startswith(a,"--"),ARGS)
    "--verify" in ARGS ? verify(dir;window) : benchmark(dir)
    GC.gc()
    CUDA.reclaim()
end

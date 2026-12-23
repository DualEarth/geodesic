for file in ("CloudForecast", "SigmaDynamics", "SigmaAdjoint", "SigmaWindow", "AtmosphericAnalysis")
    include(joinpath(@__DIR__,"..","..","ji",file*".jl"))
end
if "--gpu" in ARGS
    include("../../ji/Atmosphere.jl")
    include("../../ji/GPUWindow.jl")
    using .Atmosphere
    using CUDA
    CUDA.allowscalar(false)
end

function window_inputs(dir)
    grid,state = SigmaDynamics.read_sigma(joinpath(dir,"atmosphere.dat"))
    file = joinpath(dir,"observed.f32")
    c = length(state.ps)
    count,extra = divrem(filesize(file),sizeof(Float32)*c)
    extra == 0 && count in (1,2,4,8) || error("Expected 1, 2, 4 or 8 complete GOES images")
    masks = read!(file,Matrix{Float32}(undef,c,count))
    grid,state,masks
end

function cuda_model(dir,grid,state)
    geometry = read_geometry(joinpath(dir,"sigma.geometry"),grid)
    boundary = read_boundary(joinpath(dir,"sigma.boundary"),grid;ps=state.ps)
    initial = read_memory(joinpath(dir,"sigma.memory"),state)
    steps = round(Int,sqrt((length(state.ps)-2)/10))
    model = build(grid,10800.0/steps;gpu=true,donor=false,closure=geometry,moist=true,dry=true,
                  convection=:deep,boundary,exchange=true,memory=true)
    model,initial,steps
end

function solve_case(dir,gpu; free=false,method=:opacity)
    grid,state,masks = window_inputs(dir)
    hours = 3*size(masks,2)
    println("Atmospheric solve ",dir," hours ",hours)
    flush(stdout)
    analysis,summary = if gpu
        model,initial,steps = cuda_model(dir,grid,state)
        seconds = @elapsed result = GPUWindow.solve!(model,grid,initial,masks,steps;method)
        (;before,after,bound) = result
        open(joinpath(dir,"atmospheric_scans.csv"),"w") do io
            println(io,"hours_from_cutoff,cells,cost_before,cost_after,mae_before,mae_after")
            for j in axes(masks,2)
                println(io,join((3*j-hours,count(>=(0),view(masks,:,j)),before.costs[j],after.costs[j],
                                 before.errors[j],after.errors[j]),","))
            end
        end
        println("Julia CUDA solve seconds ",seconds," including first-use compilation")
        if free
            # Successful backtracking leaves the accepted terminal state on device.
            # On rejection the last candidate must be replaced by the control.
            bound == 0 && GPUWindow.advance!(model,initial,steps*size(masks,2))
            buffers = cloud_operator(grid,initial;method)
            output = joinpath(dir,"julia-free.f32")
            open(output*".part","w") do io
                for _ in 1:16
                    w = GPUWindow.cloud_forecast!(model,grid,steps,buffers)
                    write(io,Float32.(w))
                end
            end
            mv(output*".part",output;force=true)
        end
        result.analysis,(before.mae,after.mae,bound)
    else
        hours == 3 || error("Longer atmospheric windows require --gpu")
        AtmosphericAnalysis.fit(grid,state,vec(masks))
    end
    open(joinpath(dir,"adjusted.f64"),"w") do io
        for data in (analysis.θ,analysis.q,analysis.qc)
            write(io,data)
        end
    end
    open(joinpath(dir,"atmospheric.csv"),"w") do io
        println(io,"mae_before,mae_after,path_limit_kg_m2")
        println(io,join(summary,","))
    end
    println("Julia atmospheric rerun ",summary)
    flush(stdout)
end

if abspath(PROGRAM_FILE) == @__FILE__
    methods = [Symbol(split(a,'=')[2]) for a in ARGS if startswith(a,"--cloud=")]
    method = isempty(methods) ? :opacity : only(methods)
    gpu = "--gpu" in ARGS
    !gpu && method != :opacity && error("Experimental cloud operators require CUDA")
    gpu && !(method in Atmosphere.cloud_methods) && error("Unknown cloud operator")
    for dir in filter(a -> !startswith(a,"--"),ARGS)
        solve_case(dir,gpu;free="--free" in ARGS,method)
        if gpu
            version = method == :opacity ? "cuda-deep-memory-centered-v3" : "cuda-deep-memory-centered-v4-$(method)"
            write(joinpath(dir,"operator.txt"),version)
        end
        GC.gc()
        "--gpu" in ARGS && CUDA.reclaim()
    end
end

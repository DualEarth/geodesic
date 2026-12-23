# A separate experiment from the shared-cutoff comparison. Both arms start
# three hours before cutoff. Score written outputs in a subsequent process.
"--gpu" in ARGS || error("Use --gpu for this benchmark")
include("scripts/forecast/atmospheric.jl")

function window_pair(source,out,method)
    grid,state,masks = window_inputs(source)
    size(masks,2)==1 || error("Expected exactly one three-hour target")
    model,s,steps = cuda_model(source,grid,state)
    op = cloud_operator(grid,s;method)
    mkpath(out)
    println("CUDA window ",source," ",method)
    elapsed = @elapsed result = GPUWindow.solve!(model,grid,s,masks,steps;method)
    @assert isapprox(result.analysis.q*grid.ds,s.q*grid.ds)
    println("Window fit ",result.before.mae," to ",result.after.mae," bound ",result.bound)
    open(joinpath(out,"fit.csv"),"w") do io
        println(io,"method,before,after,bound,solve_seconds")
        println(io,join((method,result.before.mae,result.after.mae,result.bound,elapsed),","))
    end
    for (arm,analysis) in (("zero",s),("corrected",result.analysis))
        cutoff = GPUWindow.advance!(model,analysis,steps)
        fit = cloud_loss!(op,grid,cutoff,masks[:,1];gradient=false)
        expected = arm=="zero" ? result.before : result.after
        isapprox(fit.mae,expected.mae;atol=1e-10) || error("Non-reproducible replay")
        for h in 3:3:48
            fraction = GPUWindow.cloud_forecast!(model,grid,steps,op)
            all(v -> isfinite(v) && 0 <= v <= 1,fraction) || error("Invalid fraction")
            write(joinpath(out,"$arm-$h.f32"),Float32.(fraction))
        end
    end
    flush(stdout)
end

source,root,method = filter(a -> !startswith(a,"--"),ARGS)
for day in ("18","19","20")
    window_pair(joinpath(source,day,"control","starts","3"),joinpath(root,day,"window-"*method),Symbol(method))
    GC.gc()
    CUDA.reclaim()
end

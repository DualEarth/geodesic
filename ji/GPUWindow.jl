module GPUWindow

using CUDA
using ..Atmosphere
using ..SigmaDynamics: state_like
using ..SigmaWindow: vapor_column!

"""Evaluate only against valid pixels. The forward model and its loss share
the same column operator and the column graph supplies its transpose."""
function observation(m,s,obs; method=:opacity)
    cloud_loss!(cloud_operator(m,s;method),m,s,obs)
end

function advance!(model,s,steps)
    load_state!(model,s)
    for _ in 1:steps
        load_state!(model,forward!(model))
    end
    values_of(model.input)
end

function evaluate!(model,m,s,obs,steps;method=:opacity)
    observation(m,advance!(model,s,steps),obs;method)
end

"""Free forecast. Only the final two-dimensional image leaves the GPU."""
function cloud_forecast!(model,m,steps,op)
    y = advance!(model,values_of(model.input),steps)
    all(a -> all(isfinite,a),y) && minimum(y.ps)>20000 && maximum(y.ps)<120000 &&
        maximum(abs,y.u)<300 && minimum(y.qc)>=0 && minimum(y.q)>=0 ||
        error("Unstable free forecast")
    Array(cloud_image!(op,y))
end

"""Each column is the observation at the END of one three-hour interval.
The initial mask has already entered the background. Weight each subsequent
scan equally, normalizing its spatial weights over its own valid footprint.

Save only interval boundaries and one detailed segment. Recompute earlier
segments into the same buffers. At a boundary the incoming adjoint from
later times and the local observation derivative must be added together.
"""
function trajectory!(model,m,s,masks::AbstractMatrix,steps; gradient=false,method=:opacity,op=cloud_operator(m,s;method))
    count = size(masks,2)
    size(masks,1) == length(s.ps) && count > 0 && steps > 0 ||
        throw(ArgumentError("Expected one or more masks on the model grid"))
    costs,errors = zeros(count),zeros(count)
    load_state!(model,s)
    initial = values_of(model.input)
    boundaries = typeof(initial)[]
    trace = typeof(initial)[]
    current = initial
    for t in 1:count
        if gradient && t == count
            trace = checkpoints(model,current,steps)
            current = last(trace)
        else
            gradient && push!(boundaries,map(copy,current))
            current = advance!(model,current,steps)
        end
        result = cloud_loss!(op,m,current,view(masks,:,t);gradient=false)
        costs[t],errors[t] = result.cost,result.mae
    end
    all(isfinite,costs) || error("Nonfinite atmospheric window loss")
    score = (;cost=sum(costs)/count,mae=sum(errors)/count,costs,errors)
    gradient || return score
    bar = state_like(current)
    for t in count:-1:1
        if t != count
            Atmosphere.copy_fields!(first(trace),boundaries[t])
            for j in 1:steps
                load_state!(model,trace[j])
                Atmosphere.copy_fields!(trace[j+1],forward!(model))
            end
        end
        seed = cloud_loss!(op,m,last(trace),view(masks,:,t)).seed
        for k in keys(bar)
            bar[k] .+= seed[k] ./ count
        end
        bar = pullback!(model,trace,bar)
    end
    score,bar
end

function vapor_kernel!(out,m,s,bar,area,bound)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    i <= length(s.ps) && vapor_column!(out,i,m,s,bar,area,bound)
    return nothing
end

function proposal(m,s,bar,area,bound)
    q = copy(s.q)
    @cuda threads=128 blocks=cld(length(s.ps),128) vapor_kernel!(
        q,m,(;q=s.q,θ=s.θ,ps=s.ps),(;q=bar.q),area,bound)
    (;s...,q)
end

"""One bounded, column-conserving vapor update with a full nonlinear
rerun at each trial. Never inspect any observations after the cutoff."""
function solve!(model,m,s,masks,steps;method=:opacity)
    op = cloud_operator(m,s;method)
    before,gradient = trajectory!(model,m,s,masks,steps;gradient=true,op)
    initial = map(CuArray,s)
    geom = map(CuArray,(;area=m.area,ds=m.ds,σ=m.σ))
    area = sum(m.area)
    all(x->all(isfinite,x),gradient) || error("Nonfinite CUDA gradient")
    for bound in (0.02,0.01,0.005,0.0025)
        candidate = proposal(geom,initial,gradient,area,bound)
        minimum(candidate.q)>=0 || error("Negative vapor increment")
        candidate.q*geom.ds ≈ initial.q*geom.ds || error("Vapor adjustment lost column water")
        after = trajectory!(model,m,candidate,masks,steps;op)
        if after.cost < before.cost && after.mae < before.mae
            return (;analysis=map(Array,candidate),before,after,bound)
        end
    end
    (;analysis=s,before,after=before,bound=0.0)
end

function fit(m,s,obs,geo; convection=false,boundary=nothing,exchange=false,donor=true)
    n = round(Int,sqrt((length(s.ps)-2)/10))
    model = build(m,10800.0/n;gpu=true,donor,closure=geo,moist=true,dry=true,convection,boundary,exchange,
                  memory=haskey(s,:cumulus))
    result = solve!(model,m,s,reshape(obs,length(s.ps),:),n)
    result.analysis,(result.before.mae,result.after.mae,result.bound)
end
end

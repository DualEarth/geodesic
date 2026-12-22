module GPUWindow

using CUDA
using ..Atmosphere
using ..SigmaDynamics: state_like
using ..SigmaWindow: redistribute_vapor

"""Opacity observation and its pullback on the device. Weights are zero
outside the quality-controlled GOES footprint."""
function terminal!(m,s,obs,weights,seed,cost,mae)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    if i <= length(obs)
        @inbounds begin
            path = 0.0
            for k in eachindex(m)
                q = s.qc[i,k]+(haskey(s,:cumulus) ? s.cumulus[i,k] : 0.0)
                path += m[k]*0.5*(q+sqrt(q*q+1e-20))
            end
            path /= 9.806
            clear = exp(-s.ps[i]*path/0.04)
            error = 1-clear-obs[i]
            cost[i] = 0.5*weights[i]*error^2
            mae[i] = weights[i]*abs(error)
            delta = weights[i]*error*clear/0.04
            seed.ps[i] = delta*path
            for k in eachindex(m)
                q = s.qc[i,k]+(haskey(s,:cumulus) ? s.cumulus[i,k] : 0.0)
                seed.qc[i,k] = delta*s.ps[i]*m[k]*0.5*(1+q/sqrt(q*q+1e-20))/9.806
                if haskey(s,:cumulus)
                    seed.cumulus[i,k] = seed.qc[i,k]
                end
            end
        end
    end
    return nothing
end

function observation(m,s,obs)
    length(obs) == length(m.area) && all(x -> x == -1 || 0 <= x <= 1,obs) ||
        throw(ArgumentError("Invalid GOES mask"))
    w = m.area .* (obs .>= 0)
    sum(w) > 0 || error("Empty GOES mask")
    w ./= sum(w)
    seed = state_like(s)
    cost,mae = similar(s.ps),similar(s.ps)
    @cuda threads=128 blocks=cld(length(w),128) terminal!(CuArray(m.ds),s,CuArray(obs),CuArray(w),seed,cost,mae)
    (;cost=sum(cost),mae=sum(mae),seed)
end

function advance!(model,s,steps)
    load_state!(model,s)
    for _ in 1:steps
        load_state!(model,forward!(model))
    end
    values_of(model.input)
end

function evaluate!(model,m,s,obs,steps)
    observation(m,advance!(model,s,steps),obs)
end

"""Reuse host buffers across forecast leads instead of allocating two
full-resolution three-dimensional fields at each output time."""
function forecast_buffers(s)
    (;water=similar(s.qc),cumulus=similar(s.qc),ps=similar(s.ps),path=similar(s.ps))
end

"""Free forecast of column opacity. No observations enter this step."""
function cloud_forecast!(model,m,steps,buffers)
    y = advance!(model,values_of(model.input),steps)
    all(a -> all(isfinite,a),y) && minimum(y.ps)>20000 && maximum(y.ps)<120000 &&
        maximum(abs,y.u)<300 && minimum(y.qc)>=0 && minimum(y.q)>=0 ||
        error("Unstable free forecast")
    (;water,cumulus,ps,path) = buffers
    copyto!(water,y.qc)
    haskey(y,:cumulus) && (water .+= copyto!(cumulus,y.cumulus))
    copyto!(ps,y.ps)
    path .= (water*m.ds) .* ps ./ 9.806
    -expm1.(-max.(path,0.0)./0.04)
end

"""Each column is the observation at the END of one three-hour interval.
The initial mask has already entered the background. Weight each subsequent
scan equally, normalizing its spatial weights over its own valid footprint.

Save only interval boundaries and one detailed segment. Recompute earlier
segments into the same buffers. At a boundary the incoming adjoint from
later times and the local observation derivative must be added together.
"""
function trajectory!(model,m,s,masks::AbstractMatrix,steps; gradient=false)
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
        result = observation(m,current,view(masks,:,t))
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
        seed = observation(m,last(trace),view(masks,:,t)).seed
        for k in keys(bar)
            bar[k] .+= seed[k] ./ count
        end
        bar = pullback!(model,trace,bar)
    end
    score,bar
end

"""One bounded, column-conserving vapor update with a full nonlinear
rerun at each trial. Never inspect any observations after the cutoff."""
function solve!(model,m,s,masks,steps)
    before,gradient = trajectory!(model,m,s,masks,steps;gradient=true)
    bar = map(Array,gradient)
    all(x->all(isfinite,x),bar) || error("Nonfinite CUDA gradient")
    for bound in (0.02,0.01,0.005,0.0025)
        candidate = redistribute_vapor(m,s,bar,bound)
        minimum(candidate.q)>=0 || error("Negative vapor increment")
        candidate.q*m.ds ≈ s.q*m.ds || error("Vapor adjustment lost column water")
        after = trajectory!(model,m,candidate,masks,steps)
        if after.cost < before.cost && after.mae < before.mae
            return (;analysis=candidate,before,after,bound)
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

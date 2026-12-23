module Atmosphere

using CUDA, Enzyme
using ..SigmaDynamics: R, cp, pref, κ, cloud_saturation, adjust_phase

export build, forward!, backward!, read_geometry, read_boundary, load_state!, values_of, gradients, checkpoints, pullback!
export read_memory, cloud_operator, cloud_image!, cloud_pullback!, cloud_loss!

struct Field{A}
    value::A
    bar::A
end

struct Plan
    gpu::Bool
    forward::Vector{Function}
    reverse::Vector{Function}
    buffers::Vector{Field}
end
Plan(gpu) = Plan(gpu, Function[], Function[], Field[])

function allocate!(p, dims)
    a = p.gpu ? CUDA.zeros(Float64,dims...) : zeros(Float64,dims...)
    x = Field(a,zero(a))
    push!(p.buffers,x)
    x
end

values_of(x) = map(t -> t.value,x)
gradients(x) = map(t -> t.bar,x)

function device_forward(f,m,x,y,n)
    i = (blockIdx().x-Int32(1))*blockDim().x + threadIdx().x
    if i <= n
        f(i,blockIdx().y,m,x,y)
    end
    return nothing
end

function device_reverse(f,m,x,dx,y,dy,n)
    i = (blockIdx().x-Int32(1))*blockDim().x + threadIdx().x
    if i <= n
        Enzyme.autodiff_deferred(Reverse,Const(f),Const,Const(i),Const(blockIdx().y),
                                 Const(m),Duplicated(x,dx),Duplicated(y,dy))
    end
    return nothing
end

function column_forward(f,m,x,y,n,layers)
    i = (blockIdx().x-Int32(1))*blockDim().x + threadIdx().x
    if i <= n
        for k in 1:layers
            f(i,k,m,x,y)
        end
    end
    return nothing
end

function column_reverse(f,m,x,dx,y,dy,n,layers)
    i = (blockIdx().x-Int32(1))*blockDim().x + threadIdx().x
    if i <= n
        for k in layers:-1:1
            Enzyme.autodiff_deferred(Reverse,Const(f),Const,Const(i),Const(k),
                                     Const(m),Duplicated(x,dx),Duplicated(y,dy))
        end
    end
    return nothing
end

function cpu_loop(f,m,x,y,n,layers)
    for k in 1:layers, i in 1:n
        f(i,k,m,x,y)
    end
    nothing
end

function schedule!(p,f,m,input,output,n,layers;column=false)
    x,dx = values_of(input),gradients(input)
    y,dy = values_of(output),gradients(output)
    if p.gpu && column
        blocks = cld(n,128)
        push!(p.forward, () -> (@cuda threads=128 blocks=blocks column_forward(f,m,x,y,n,layers)))
        push!(p.reverse, () -> (@cuda threads=128 blocks=blocks column_reverse(f,m,x,dx,y,dy,n,layers)))
    elseif p.gpu
        blocks = (cld(n,128),layers)
        push!(p.forward, () -> (@cuda threads=128 blocks=blocks device_forward(f,m,x,y,n)))
        push!(p.reverse, () -> begin
            get(ENV,"TRACE_AD","") == "1" && println("Reverse ",f)
            @cuda threads=128 blocks=blocks device_reverse(f,m,x,dx,y,dy,n)
            get(ENV,"TRACE_AD","") == "1" && CUDA.synchronize()
        end)
    else
        push!(p.forward, () -> cpu_loop(f,m,x,y,n,layers))
        push!(p.reverse, () -> Enzyme.autodiff(Reverse,cpu_loop,Const,Const(f),Const(m),
                         Duplicated(x,dx),Duplicated(y,dy),Const(n),Const(layers)))
    end
    output
end

"""Each operation writes fresh outputs. Its transpose consumes their seeds
and accumulates into the input shadows, including shared mesh neighbors."""
function op!(p,f,m,input,shapes,n,layers=1;column=false)
    output = map(dims -> allocate!(p,dims),shapes)
    schedule!(p,f,m,input,output,n,layers;column)
end

function linear!(p,f,transpose,m,input,shapes,n,layers=1)
    output = op!(p,f,m,input,shapes,n,layers)
    dx,dy = gradients(input),gradients(output)
    p.reverse[end] = if p.gpu
        () -> (@cuda threads=128 blocks=(cld(n,128),layers) device_forward(transpose,m,dy,dx,n))
    else
        () -> cpu_loop(transpose,m,dy,dx,n,layers)
    end
    output
end

function copy_fields!(dst,src)
    keys(dst) == keys(src) || throw(ArgumentError("Atmospheric fields do not match"))
    for key in keys(src)
        size(dst[key]) == size(src[key]) || throw(DimensionMismatch("Incorrect shape for $key"))
        dst[key] === src[key] || copyto!(dst[key],src[key])
    end
    dst
end

load_state!(model,s) = copy_fields!(values_of(model.input),s)

function forward!(model)
    for call in model.plan.forward
        call()
    end
    values_of(model.output)
end

function backward!(model,seed; rain=nothing, budget=(;))
    for field in model.plan.buffers
        fill!(field.bar,0.0)
    end
    copy_fields!(gradients(model.output),seed)
    isnothing(rain) || copyto!(model.rain.bar,rain)
    for (stage,fields) in pairs(budget), (name,values) in pairs(fields)
        copyto!(model.budget[stage][name].bar,values)
    end
    for call in Iterators.reverse(model.plan.reverse)
        call()
    end
    gradients(model.input)
end

function checkpoints(model,s,steps)
    load_state!(model,s)
    history = [map(copy,values_of(model.input))]
    for j in 1:steps
        push!(history,map(copy,forward!(model)))
        j == steps || load_state!(model,last(history))
    end
    history
end

"""Recompute one step at a time from resident trajectory checkpoints."""
function pullback!(model,history,seed)
    bar = map(copy,seed)
    for j in length(history)-1:-1:1
        load_state!(model,history[j])
        forward!(model)
        copy_fields!(bar,backward!(model,bar))
    end
    bar
end

# A constant-size neighborhood keeps the reverse pass in registers.
macro stencil(loop)
    iter, body = loop.args
    idx, range = iter.args
    @assert range.args[2] == 1
    esc(Expr(:block, [:(let $idx = $j; $body; end) for j in 1:range.args[3]]...))
end

include("GeodesicOperators.jl")
include("Stabilization.jl")
include("Microphysics.jl")
include("ConvectiveAdjustment.jl")
include("SurfaceExchange.jl")
include("ShallowConvection.jl")
include("DeepConvection.jl")
include("PlumeTransport.jl")
include("CloudMemory.jl")
include("CloudObservation.jl")
include("CloudBudget.jl")

function build(m,dt; gpu=true, donor=false, closure=nothing, moist=false, convection=false,
               dynamics=true, stabilize=!isnothing(closure), dry=false, finish=true,
               boundary=nothing,exchange=false,memory=false,budget=false)
    convection in (true,false,:deep) || error("Unknown plume configuration")
    memory && convection === false && error("Cumulus memory requires convection")
    convection !== false && !moist && error("Convection requires moist physics")
    p = Plan(gpu)
    c,e,k = length(m.area),length(m.dc),length(m.ds)
    geometry = gpu ? map(CuArray,m) : m
    shapes = (;ps=(c,), θ=(c,k), u=(e,k), q=(c,k), qc=(c,k))
    input = map(dims -> allocate!(p,dims),shapes)
    state = dynamics ? rk4_graph!(p,geometry,input,dt,donor) : input
    history = memory ? map(d -> allocate!(p,d),(;cover=(c,k),cumulus=(c,k),previous=(c,k))) : (;)
    input = (;input...,history...)
    g = isnothing(closure) ? nothing : gpu ? map(x -> x isa AbstractArray ? CuArray(x) : x,closure) : closure
    transported = state
    if stabilize
        state = stabilize!(p,geometry,g,state,dt)
    end
    stabilized = state
    rain,evaporation,buoyancy,sensible = nothing,nothing,nothing,nothing
    b = isnothing(boundary) ? nothing : gpu ? map(x -> x isa AbstractArray ? CuArray(x) : x,boundary) : boundary
    if convection !== false || exchange
        isnothing(b) && error("Surface or convective physics needs boundary inputs")
        state,buoyancy,evaporation,sensible = exchange!(p,geometry,g,b,state,dt,exchange)
    end
    exchanged = state
    wet = (;)
    if moist
        state, rain, clouds, wet = microphysics!(p,geometry,g,state,dt,convection,finish,b,buoyancy,history)
        history = memory ? memory_fields!(p,geometry,state,history,clouds,dt) : (;)
    end
    dry && (state = convective_adjustment!(p,geometry,state))
    output = (;state...,history...)
    stages = (;initial=input,transport=transported,stabilization=stabilized,
              surface=exchanged,wet...,dry=output)
    diagnostics = budget ? inventory_graph!(p,m,stages) : (;)
    (;plan=p,input,output,rain,evaporation,sensible,budget=diagnostics)
end
end

# Included in Atmosphere so the same column graph runs on CPU and CUDA.
# Columns run top to bottom. Enzyme visits the very same recurrence in reverse.
const cloud_methods = (:opacity, :random, :adjacent)
const opacity_scale = 0.040    # kg/m², historical whole-column proxy
const detection_scale = 0.005 # kg/m² in cloud, experimental thin-cloud response

@inline smooth_water(q,ε) = 0.5*(q+sqrt(q*q+ε*ε))

# Bounded differentiable approximation of clamp(z,0,1), with a transition
# width of 0.01 in the uniform total-water distribution's cumulative probability.
@inline area_fraction(z) = 0.5 + (z-0.5)/(sqrt(z*z+1e-4)+sqrt((z-1)^2+1e-4))

@inline function detected(cover,path)
    -cover*expm1(-smooth_water(path,1e-12)/(detection_scale*(cover+1e-8)))
end

@inline function layer_fraction(i,k,m,x,mass)
    @inbounds begin
        qc = x.qc[i,k]
        tl = x.θ[i,k]*Π(m,x.ps[i],k)-lv*qc/cp
        σ = mid(m,k)
        qs,_ = cloud_saturation(tl,σ*x.ps[i])
        # Integrate P(total water > saturation) using the same uniform
        # distribution as adjust_phase. Its slope correction cancels.
        width = (1-critical(σ))*qs
        f = area_fraction(0.5+0.5*(x.q[i,k]+qc-qs)/(width+1e-14))
        resolved = detected(f,qc*mass)
        convective = haskey(x,:cumulus) ? detected(x.cover[i,k],x.cumulus[i,k]*mass) : 0.0
        resolved+(1-resolved)*convective
    end
end

# Conditional chance of cloud given the preceding layer was clear.
# The correlated case uses a regularized Hamacher product for the joint
# cloudy fraction. A gap resets it to random overlap. No cloud-class switch.
@inline overlap(f,prev,::Val{:random}) = f
@inline overlap(f,prev,::Val{:adjacent}) = f*(f+1e-10)/(f+(1-f)*prev+1e-10)

function cloud_layer(i,k,m,x,y)
    @inbounds begin
        mass = x.ps[i]*m.ds[k]/gravity
        prev = k == 1 ? 0.0 : y.layer[i,k-1]
        seen = k == 1 ? 0.0 : y.cloud[i,k-1]
        if m.method isa Val{:opacity}
            q = x.qc[i,k]+(haskey(x,:cumulus) ? x.cumulus[i,k] : 0.0)
            # Retain the historical smooth positive part used by the adjoint.
            f = -expm1(-mass*smooth_water(q,1e-10)/opacity_scale)
            conditional = f
        else
            f = layer_fraction(i,k,m,x,mass)
            conditional = overlap(f,prev,m.method)
        end
        y.layer[i,k] = f
        cloud = seen+(1-seen)*conditional
        if haskey(x,:deck) && k == length(m.ds)
            # The WebGPU frame provides a column path but no layer profile.
            cloud += (1-cloud)*(-expm1(-x.deck[i]/opacity_scale))
        end
        y.cloud[i,k] = cloud
    end
    nothing
end

"""Reusable, differentiable column observation graph. Only copy input fields
participating in this operator. No full three-dimensional host transfers."""
function cloud_operator(m,s; method=:opacity,gpu=true)
    method in cloud_methods || throw(ArgumentError("Unknown cloud operator $method"))
    c,k = size(s.qc)
    haskey(s,:cumulus) && !haskey(s,:cover) && method != :opacity &&
        throw(ArgumentError("Cumulus water requires cover"))
    p = Plan(gpu)
    fields = (;ps=(c,),qc=(c,k))
    method != :opacity && (fields = (;fields...,q=(c,k),θ=(c,k)))
    if haskey(s,:cumulus)
        fields = (;fields...,cumulus=(c,k))
        method != :opacity && (fields = (;fields...,cover=(c,k)))
    end
    haskey(s,:deck) && (fields = (;fields...,deck=(c,)))
    input = map(dims -> allocate!(p,dims),fields)
    geom = (;σ=m.σ,ds=m.ds)
    gpu && (geom = map(CuArray,geom))
    output = op!(p,cloud_layer,(;geom...,method=Val(method)),input,
                 (;layer=(c,k),cloud=(c,k)),c,k;column=true)
    (;plan=p,input,output)
end

function cloud_image!(op,s)
    for (name,x) in pairs(op.input)
        size(x.value)==size(s[name]) || throw(DimensionMismatch("Wrong size for $name"))
        copyto!(x.value,s[name])
    end
    y = forward!(op)
    @view y.cloud[:,end]
end

"""Transpose of cloud_image! at the last evaluated state. The gradient
returned here owns its storage, including zeros for unobserved fields."""
function cloud_pullback!(op,s,seed)
    dy = map(zero,values_of(op.output))
    @views dy.cloud[:,end] .= seed
    dx = backward!(op,dy)
    NamedTuple{keys(s)}(map(name -> haskey(dx,name) ? copy(dx[name]) : zero(s[name]),keys(s)))
end

function cloud_loss!(op,m,s,obs; gradient=true)
    length(obs)==length(m.area) && all(x -> x == -1 || 0 <= x <= 1,obs) ||
        throw(ArgumentError("Invalid GOES mask"))
    w = m.area .* (obs .>= 0)
    total = sum(w)
    total > 0 || error("Empty GOES mask")
    w ./= total
    transfer = op.plan.gpu ? CuArray : identity
    weights = transfer(w)
    diff = cloud_image!(op,s) .- transfer(obs)
    cost = 0.5*sum(weights .* diff.^2)
    mae = sum(weights .* abs.(diff))
    seed = gradient ? cloud_pullback!(op,s,weights .* diff) : nothing
    (;cost,mae,seed)
end

module SigmaWindow

using ..SigmaDynamics
using ..SigmaAdjoint
using ..CloudForecast: exner, saturation, cp, lv, g, path_scale
export integrate, image_loss, window_gradient, increment, redistribute_vapor

function integrate(m,s,steps,dt)
    scratch = rk_workspace(m,s)
    checkpoints = [s]
    for _ in 1:steps
        next = state_like(s)
        atmospheric_step!(next,scratch,m,last(checkpoints),dt)
        all(x->all(isfinite,x),next) && minimum(next.ps)>20000 || error("Divergent trajectory")
        push!(checkpoints,next)
    end
    checkpoints
end

# Smooth positive part for the observation operator only. Centered tracer
# transport can undershoot, so diagnose the undershoots separately.
@inline positive(x) = 0.5*(x+hypot(x,1e-10))
@inline positive_derivative(x) = 0.5*(1+x/hypot(x,1e-10))

function image_loss(m,s,obs)
    weight = sum(m.area[i] for i in eachindex(obs) if obs[i]>=0)
    weight>0 || error("Empty image")
    cost,mae = 0.0,0.0
    seed=state_like(s)
    for i in eachindex(obs)
        obs[i]<0 && continue
        column=sum(m.ds[k]*positive(s.qc[i,k]) for k in eachindex(m.ds))/g
        transmittance=exp(-s.ps[i]*column/path_scale)
        error_i=1-transmittance-obs[i]
        area=m.area[i]/weight
        cost+=0.5*area*error_i^2
        mae+=area*abs(error_i)
        dw=area*error_i*transmittance/path_scale
        seed.ps[i]=dw*column
        for k in eachindex(m.ds)
            seed.qc[i,k]=dw*s.ps[i]*m.ds[k]*positive_derivative(s.qc[i,k])/g
        end
    end
    (;cost,mae,seed)
end

function window_gradient(m,checkpoints,dt,obs)
    sensitivity = image_loss(m,last(checkpoints),obs).seed
    for j in length(checkpoints)-1:-1:1
        sensitivity = reverse_step(m,checkpoints[j],dt,sensitivity)
    end
    sensitivity
end

"""Bounded initial phase transfer along the gradient, with mass and latent heat
compensation. Its control is a column path in kg/m², distributed across
eligible layers proportional to available condensate or moist vapor."""
function increment(m,s,bar,max_path)
    next = deepcopy(s)
    totalarea = sum(m.area)
    for i in eachindex(s.ps)
        # The loss is area-normalized. Undo the local weight for preconditioning.
        scale = totalarea/m.area[i]
        cap = 0.2*cp/lv
        for sign in (-1,1)
            amount = 0.0
            for k in eachindex(m.ds)
                Π = exner(s.ps[i],m.σ[k],m.σ[k+1])
                p = s.ps[i]*(m.σ[k]+m.σ[k+1])/2
                grad = bar.qc[i,k]-bar.q[i,k]+bar.θ[i,k]*lv/(cp*Π)
                sign*grad>=0 && continue
                available = sign<0 ? s.qc[i,k] :
                    max(0.0,s.q[i,k]-0.85*saturation(s.θ[i,k]*Π,p))
                change = min(cap,available,max_path*scale*abs(grad)*path_scale/(s.ps[i]*m.ds[k]/g))
                amount += change*s.ps[i]*m.ds[k]/g
                next.qc[i,k] += sign*change
            end
            limiter = amount>max_path ? max_path/amount : 1.0
            for k in eachindex(m.ds)
                dq = next.qc[i,k]-s.qc[i,k]
                sign*dq>0 || continue
                dq *= limiter
                next.qc[i,k] = s.qc[i,k]+dq
                next.q[i,k] = s.q[i,k]-dq
                next.θ[i,k] = s.θ[i,k]+dq*lv/(cp*exner(s.ps[i],m.σ[k],m.σ[k+1]))
            end
        end
    end
    next
end

"""Move vapor between layers in the same column. A local phase change alone
would be undone by saturation adjustment. Choose an exchange with negative
directional derivative per kg/m² and leave column water and enthalpy fixed."""
function redistribute_vapor(m,s,bar,max_path)
    next = deepcopy(s)
    area = sum(m.area)
    for i in eachindex(s.ps)
        vapor_column!(next.q,i,m,s,bar,area,max_path)
    end
    next
end

# Shared CPU/CUDA preconditioner. Only the vapor array is changed.
function vapor_column!(out,i,m,s,bar,area,max_path)
    @inbounds begin
        src, dst = 0, 0
        highest, lowest = -Inf, Inf
        available, capacity = 0.0, 0.0
        for k in eachindex(m.ds)
            p = s.ps[i] * (m.σ[k] + m.σ[k+1]) / 2
            p >= 15000 || continue
            mass = s.ps[i] * m.ds[k] / g
            price = bar.q[i,k] / mass
            supply = 0.05 * s.q[i,k] * mass
            if price > highest && supply > 1e-6
                highest, src, available = price, k, supply
            end
            Π = exner(s.ps[i],m.σ[k],m.σ[k+1])
            qs, _ = SigmaDynamics.cloud_saturation(s.θ[i,k] * Π,p)
            room = max(0.0,min(0.05 * qs,1.05 * qs - s.q[i,k])) * mass
            if price < lowest && room > 1e-6
                lowest, dst, capacity = price, k, room
            end
        end
        highest > lowest || return nothing
        sensitivity = (highest - lowest) * path_scale * area / m.area[i]
        move = min(available,capacity,max_path * min(1.0,sensitivity))
        out[i,src] -= move * g / (s.ps[i] * m.ds[src])
        out[i,dst] += move * g / (s.ps[i] * m.ds[dst])
    end
    nothing
end
end

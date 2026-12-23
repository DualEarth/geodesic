"""Mixed-phase saturation used by WebGCM's uniform total-water distribution.
The effective slope is the model's linearization, distinct from the derivative
of this routine that is used by the adjoint."""
@inline function cloud_saturation(T, p)
    ramp = clamp((T - 235.15) / (273.15 - 235.15), 0.0, 1.0)
    liquid = 1 - (1 - ramp)^2.2
    water = 611.2 * exp(17.67 * (T - 273.15) / (T - 29.65))
    ice = 611.21 * exp(22.587 * (T - 273.16) / (T + 0.7))
    es = liquid * water + (1 - liquid) * ice
    dry = p - (1 - 0.622) * es
    qs = dry > 0 ? 0.622 * es / dry : 1.0
    slope = qs * (2.5e6 + (1 - liquid) * 3.34e5) / ((R / 0.622) * T^2)
    qs, slope
end

@inline function adjust_phase(θ,q,qc,p,Π,critical)
    latent = 2.5e6
    liquid_T = θ*Π - latent*qc/cp
    qs, slope = cloud_saturation(liquid_T,p)
    a = inv(1 + latent*slope/cp)
    width = a*(1 - critical)*qs
    excess = a*(q + qc - qs)
    cloud = if excess >= width
        excess
    elseif excess > -width
        (excess + width)^2 / (4*width)
    else
        0.0
    end
    change = cloud - qc
    θ + latent*change/(cp*Π), q - change, cloud
end

"""Adjust condensate, vapor and potential temperature at fixed total water
and moist enthalpy. This is the default uniform closure without aerosol
forcing, plume detrainment or ice nucleation."""
function condense!(s, m)
    for k in eachindex(m.ds)
        top, bottom = m.σ[k], m.σ[k+1]
        mid = (top + bottom) / 2
        critical = 0.75 + (0.975 - 0.75) * exp(1 - inv(mid)^2)
        factor = (bottom^(1+κ) - top^(1+κ)) / ((1+κ) * m.ds[k])
        for i in eachindex(s.ps)
            Π = (s.ps[i] / pref)^κ * factor
            s.θ[i,k],s.q[i,k],s.qc[i,k] = adjust_phase(
                s.θ[i,k],s.q[i,k],s.qc[i,k],mid*s.ps[i],Π,critical)
        end
    end
    nothing
end

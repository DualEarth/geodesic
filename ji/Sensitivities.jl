module Sensitivities
using ..CloudForecast
using ..CloudForecast: wind_rates, band_weights, path_scale, g
using ..Assimilation

export physical_window, background_gradient

"""Construct a window with the incident wind directions and the prior cloud opacity
computed from the physical background. The pressure vector is in Pa."""
function physical_window(a,obs,ps,qc,u)
    base = Window(a,obs)
    rates,n = wind_rates(a.grid,u)
    mass = Float64.(diff(a.grid.σ)) ./ g
    for i in eachindex(ps)
        path = sum(max(0.0,qc[i,k])*mass[k] for k in axes(qc,2))
        base.background[i,1] = opacity(ps[i]*path)
    end
    Window(a.grid,rates,n,base.observations,base.area,base.background,base.turnover)
end

"""Reverse the observation loss at the uncorrected background. Piecewise
derivative for a fixed substep count, active upwind faces and positive qc.
The initial condensate, pressure and wind arrays are independent inputs."""
function background_gradient(a,obs)
    ps,qc,u = Float64.(a.state.ps),Float64.(a.state.qc),Float64.(a.state.u)
    w = physical_window(a,obs,ps,qc,u)
    dr = zeros(size(w.rate))
    cost,dc,_ = objective_gradient(w,w.background;rate_gradient=dr)
    dps,dqc,du = zeros(size(ps)),zeros(size(qc)),zeros(size(u))
    mass = Float64.(diff(a.grid.σ)) ./ g
    for i in eachindex(ps)
        bar = dc[i,1]*(1-w.background[i,1])/path_scale
        for k in axes(qc,2)
            qc[i,k] > 0 || continue
            dqc[i,k] = bar*ps[i]*mass[k]
            dps[i] += bar*qc[i,k]*mass[k]
        end
    end
    weights = band_weights(a.grid)
    for b in 1:3
        dvelocity = zeros(size(u,1))
        for i in eachindex(ps), j in 1:6
            w.rate[j,i,b] > 0 || continue
            dvelocity[a.grid.edge[j,i]] += dr[j,i,b]*a.grid.inward[j,i]
        end
        for k in axes(u,2)
            weights[k,b] == 0 && continue
            @views du[:,k] .+= weights[k,b] .* dvelocity
        end
    end
    (;cost,dps,dqc,du)
end
end

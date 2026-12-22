module CloudForecast

export Grid, Atmosphere, Analysis, read_analysis, cloud_path, adjust_cloud!, rates,
       forecast, advance_cell, opacity, saturation, exner, step!, coefficients

const cp = 1003.5
const R = 287.06
const g = 9.806
const lv = 2.5e6
const p0 = 101325.0
const path_scale = 0.040

struct Grid
    neighbor::Matrix{Int32}
    edge::Matrix{Int32}
    inward::Matrix{Float32} # signed face length / area, 1/m
    area::Vector{Float32}
    σ::Vector{Float32}
end

struct Atmosphere
    ps::Vector{Float32}
    θ::Matrix{Float32}
    q::Matrix{Float32}
    qc::Matrix{Float32}
    u::Matrix{Float32} # edge-normal m/s
end

struct Analysis
    grid::Grid
    state::Atmosphere
    observed::Vector{Float32}
    prior::Vector{Float32}
end

function read_analysis(path)
    open(path) do io
        version, c, e, k = read!(io, Vector{Int32}(undef,4))
        version == 1 && c > 0 && e == 3*c-6 && 1 <= k <= 128 || error("Invalid grid header")
        sz = 16 + 4*(6*3*c + 4*c + k+1 + (3*c+e)*k)
        filesize(path) == sz || error("Unexpected analysis size")
        block(T,dims...) = read!(io, Array{T}(undef, dims...))
        field(dims...) = block(Float32,dims...)
        grid = Grid(block(Int32,6,c),block(Int32,6,c),field(6,c),field(c),field(k+1))
        all(i -> 1 <= i <= c, grid.neighbor) && all(i -> 1 <= i <= e, grid.edge) || error("Bad connectivity")
        all(>(0),grid.area) && all(>(0),diff(grid.σ)) || error("Invalid metrics")
        state = Atmosphere(field(c),field(c,k),field(c,k),field(c,k),field(e,k))
        Analysis(grid,state,field(c),field(c))
    end
end

@inline function exner(ps, top, bottom)
    κ = R/cp
    ((ps/p0)^κ) * (bottom^(1+κ) - top^(1+κ)) / ((1+κ)*(bottom-top))
end

@inline function saturation(T, p)
    es = 611.2 * exp(17.67*(T-273.15)/(T-29.65))
    dry = p - 0.378*es
    dry > 0 ? 0.622*es/dry : 1.0
end

@inline opacity(w) = -expm1(-max(0,w)/path_scale)

function cloud_path(grid, state, i)
    sum(max(0.0,state.qc[i,k]) * state.ps[i] * (grid.σ[k+1]-grid.σ[k])/g
        for k in axes(state.qc,2))
end

"""Conserve total water and liquid moist enthalpy in each layer during a mask update."""
function adjust_cloud!(a::Analysis, gain)
    0 <= gain <= 1 || error("Invalid gain")
    grid, s = a.grid, a.state
    for i in eachindex(s.ps)
        f = a.observed[i]
        0 <= f <= 1 || continue
        w = cloud_path(grid,s,i)
        change = clamp(gain*(-path_scale*log(max(0.05,1.0-f))-w), -0.02, 0.02)
        iszero(change) && continue
        best, moist = 0, 0.85
        if change > 0
            for k in axes(s.q,2)
                σ = 0.5*(grid.σ[k]+grid.σ[k+1])
                p = σ * s.ps[i]
                (p < 15000 || σ > 0.98) && continue
                T = s.θ[i,k] * exner(s.ps[i],grid.σ[k],grid.σ[k+1])
                rh = s.q[i,k] / saturation(T,p)
                if rh > moist
                    best, moist = k, rh
                end
            end
        end
        for k in axes(s.q,2)
            (change > 0 ? k != best : s.qc[i,k] <= 0) && continue
            mass = s.ps[i]*(grid.σ[k+1]-grid.σ[k])/g
            limit = 0.2*cp/lv
            dq = change > 0 ? min(change/mass, 0.05*s.q[i,k],limit) :
                 -min(-change*s.qc[i,k]/w, s.qc[i,k],limit)
            s.q[i,k] -= dq
            s.qc[i,k] += dq
            s.θ[i,k] += dq*lv/(cp*exner(s.ps[i],grid.σ[k],grid.σ[k+1]))
        end
    end
    a
end

"""Three transport velocities, thickness-weighted within lower, middle and upper σ bands."""
function band_weights(grid)
    bands = ((0.75,0.95),(0.45,0.75),(0.2,0.45))
    [max(0,min(grid.σ[k+1],bottom)-max(grid.σ[k],top))/(bottom-top)
        for k in 1:length(grid.σ)-1, (top,bottom) in bands]
end

function wind_rates(grid, u)
    c = length(grid.area)
    T = eltype(u)
    r = zeros(T,6,c,3)
    weights = band_weights(grid)
    for b in 1:3
        wind = zeros(T,size(u,1))
        for k in axes(u,2)
            weights[k,b] > 0 || continue
            @views wind .+= T(weights[k,b]) .* u[:,k]
        end
        for i in 1:c, j in 1:6
            r[j,i,b] = max(0f0,grid.inward[j,i]*wind[grid.edge[j,i]])
        end
    end
    peak = maximum(sum(r;dims=1))
    isfinite(peak) && peak <= 1 || error("Check wind or metric units")
    r, max(1,ceil(Int,10800*peak/0.85))
end
rates(grid, s) = wind_rates(grid,s.u)

# Advective form for fractional area. A constant stays constant under divergent flow.
@inline function advance_cell(x, neighbor, rate, dt, i, b)
    @inbounds begin
        center = x[i,b]
        dx = zero(center)
        for j in 1:6
            dx += rate[j,i,b]*(x[neighbor[j,i],b]-center)
        end
        center + dt*dx
    end
end

function step!(dest,x,neighbor,rate,dt)
    for b in axes(x,2), i in axes(x,1)
        @inbounds dest[i,b] = advance_cell(x,neighbor,rate,dt,i,b)
    end
    nothing
end

# Initial, untuned timescales in hours. Persistence decays more slowly than
# transport by frozen winds. The residual goes to the trailing observed mean.
function coefficients(h)
    adv = 0.65*exp(-h/12)
    keep = (1-adv)*exp(-h/42)
    Float32.((adv,keep,1-adv-keep))
end

function forecast(a::Analysis, hours; transfer=identity, advance! = step!)
    hours >= 0 && hours%3 == 0 || error("Use three-hour leads")
    r, n = rates(a.grid,a.state)
    dt = Float32(10800/n)
    init = [f >= 0 ? f : Float32(opacity(cloud_path(a.grid,a.state,i))) for (i,f) in enumerate(a.observed)]
    out = Matrix{Float32}(undef,length(init),1+hours÷3)
    out[:,1] .= init
    x = transfer(repeat(init,1,3))
    tmp = similar(x)
    neighbor, rate = transfer(a.grid.neighbor), transfer(r)
    for h in 3:3:hours
        for _ in 1:n
            advance!(tmp,x,neighbor,rate,dt)
            x,tmp = tmp,x
        end
        bands = Array(x)
        adv,keep,prior = coefficients(h)
        @views @. out[:,1+h÷3] = adv*(0.45f0*bands[:,1] + 0.30f0*bands[:,2] + 0.25f0*bands[:,3]) +
                                   keep*init + prior*a.prior
    end
    all(v -> -1f-5 <= v <= 1.00001f0, out) || error("Invalid cloud fraction")
    out
end
end

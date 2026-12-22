module Assimilation

using ..CloudForecast

export Window, trajectory, objective_gradient, solve, fit_window, transpose_step!

"""
Weak-constraint cloud analysis. The first control is the fractional cloud area
at the start of the window. Each subsequent control represents cloud formation
and loss over one 3 h interval. A bounded mixture with transported area keeps
states physical. All three bands see the same source, with different winds.
"""
struct Window
    grid::Grid
    rate::Array{Float64,3}
    steps::Int
    observations::Matrix{Float64}
    area::Vector{Float64}
    background::Matrix{Float64}
    turnover::Float64
end

function Window(a::Analysis, observations; turnover=0.3)
    c,t = size(observations)
    c == length(a.grid.area) && t >= 2 || error("Bad window dimensions")
    0 < turnover < 1 || error("Invalid turnover")
    all(f -> f == -1 || 0 <= f <= 1,observations) || error("Bad mask")
    any(>=(0),view(observations,:,t)) || error("Empty terminal image")
    rate,n = rates(a.grid,a.state)
    area = Float64.(a.grid.area)
    area ./= sum(area)/c
    bg = repeat(Float64.(a.prior),1,t)
    for i in 1:c
        bg[i,1] = opacity(cloud_path(a.grid,a.state,i))
    end
    Window(a.grid,Float64.(rate),n,Float64.(observations),area,bg,turnover)
end

const band_weights = (0.45,0.30,0.25)
function trajectory(w,control; tape=nothing)
    c,t = size(control)
    y = zeros(c,t)
    x = repeat(control[:,1],1,3)
    tmp = similar(x)
    y[:,1] .= control[:,1]
    for j in 2:t
        for _ in 1:w.steps
            isnothing(tape) || push!(tape,copy(x))
            step!(tmp,x,w.grid.neighbor,w.rate,10800.0/w.steps)
            tmp,x = x,tmp
        end
        for b in 1:3, i in 1:c
            x[i,b] = (1-w.turnover)*x[i,b] + w.turnover*control[i,j]
            y[i,j] += band_weights[b]*x[i,b]
        end
    end
    y
end

"""Exact transpose of an upwind step, including the diagonal contribution."""
function transpose_step!(dest,bar,neighbor,rate,dt)
    copyto!(dest,bar)
    for b in axes(bar,2), i in axes(bar,1), j in 1:6
        f = bar[i,b] * dt * rate[j,i,b]
        dest[i,b] -= f
        dest[neighbor[j,i],b] += f
    end
    nothing
end

# Fixed winds make the dynamics affine, so the discrete adjoint needs no
# substep tape. We retain the simulated observations at each image time.
function objective_gradient(w,control; rate_gradient=nothing)
    c,t = size(control)
    tape = isnothing(rate_gradient) ? nothing : Matrix{Float64}[]
    y = trajectory(w,control;tape)
    obsbar, grad = zeros(c,t), zeros(c,t)
    cost = 0.0
    for j in 1:t, i in 1:c
        λ = j == 1 ? 0.12 : 0.035
        penalty = control[i,j] - w.background[i,j]
        grad[i,j] = w.area[i] * λ * penalty
        cost += grad[i,j]*penalty
        obs = w.observations[i,j]
        obs < 0 && continue
        error = y[i,j]-obs
        obsbar[i,j] = w.area[i] * (j==t ? 10.0 : 1.0) * error
        cost += obsbar[i,j]*error
    end
    adj = zeros(c,3)
    tmp = similar(adj)
    for j in t:-1:2
        for b in 1:3, i in 1:c
            adj[i,b] += band_weights[b]*obsbar[i,j]
            grad[i,j] += w.turnover*adj[i,b]
            adj[i,b] *= 1-w.turnover
        end
        for _ in 1:w.steps
            if !isnothing(rate_gradient)
                before = pop!(tape)
                for b in 1:3, i in 1:c, k in 1:6
                    rate_gradient[k,i,b] += (10800.0/w.steps)*adj[i,b]*
                        (before[w.grid.neighbor[k,i],b]-before[i,b])
                end
            end
            transpose_step!(tmp,adj,w.grid.neighbor,w.rate,10800.0/w.steps)
            tmp,adj = adj,tmp
        end
    end
    for i in 1:c
        grad[i,1] += obsbar[i,1] + adj[i,1]+adj[i,2]+adj[i,3]
    end
    cost/2,grad,y
end

function solve(w; iterations=32)
    control = copy(w.background)
    trace = NamedTuple[]
    loss,grad,y = objective_gradient(w,control)
    valid = w.observations[:,end] .>= 0
    weight = w.area[valid]
    weight ./= sum(weight)
    α = 0.25
    for k in 0:iterations
        residual = y[valid,end]-w.observations[valid,end]
        push!(trace,(iteration=k, cost=loss, mae=sum(weight .* abs.(residual)),
                     rmse=sqrt(sum(weight .* residual.^2))))
        k == iterations && break
        accepted = false
        for _ in 1:15
            candidate = clamp.(control .- α .* grad,0.0,1.0)
            trial,g,predicted = objective_gradient(w,candidate)
            if trial < loss && trial <= loss + 0.0001*sum(grad .* (candidate .- control))
                loss,grad,y,control = trial,g,predicted,candidate
                α *= 1.25
                accepted = true
                break
            end
            α /= 2
        end
        accepted || break
    end
    (;control, estimates=trajectory(w,control),trace)
end

function fit_window(dir)
    a = read_analysis(joinpath(dir,"initial.dat"))
    path = joinpath(dir,"masks.f32")
    c = length(a.grid.area)
    frames = filesize(path) ÷ (4*c)
    frames >= 2 && filesize(path)==4*c*frames || error("Expected two or more images")
    obs = read!(path,Matrix{Float32}(undef,c,frames))
    w = Window(a,obs)
    result = solve(w)
    write(joinpath(dir,"posterior.f32"),Float32.(result.estimates))
    write(joinpath(dir,"control.f32"),Float32.(result.control))
    open(joinpath(dir,"iterations.csv"),"w") do io
        println(io,"iteration,cost,mae,rmse")
        for row in result.trace
            println(io, join(values(row),","))
        end
    end
    println("Window fit ",first(result.trace)," -> ",last(result.trace))
    result
end
end

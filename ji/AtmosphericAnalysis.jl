module AtmosphericAnalysis

using ..SigmaDynamics
using ..SigmaWindow

"""One atmospheric outer iteration with a backtracking acceptance test.
The objective is the terminal masked cloud opacity error three hours later."""
function fit(m,s,obs)
    grid = merge(m,(donor=true,))
    n = round(Int,sqrt((length(s.ps)-2)/10))
    dt = 10800.0/n
    trajectory = integrate(grid,s,n,dt)
    before = image_loss(grid,last(trajectory),obs)
    grad = window_gradient(grid,trajectory,dt,obs)
    all(x -> all(isfinite,x), grad) || error("Atmospheric adjoint diverged")
    for bound in (0.02,0.01,0.005,0.0025)
        candidate = increment(grid,s,grad,bound)
        candidate.q + candidate.qc ≈ s.q + s.qc || error("Phase transfer lost water")
        next = last(integrate(grid,candidate,n,dt))
        after = image_loss(grid,next,obs)
        if after.cost < before.cost && after.mae < before.mae
            return candidate, (before.mae,after.mae,bound)
        end
    end
    s,(before.mae,before.mae,0.0)
end
end

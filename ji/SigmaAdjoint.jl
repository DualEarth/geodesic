module SigmaAdjoint
using Enzyme
using ..SigmaDynamics
export reverse_step, reverse_tendency!

"""Accumulate one atmospheric tendency transpose product. The seed is consumed."""
function reverse_tendency!(bar,seed,m,s)
    w = workspace(m,s)
    Enzyme.autodiff(Reverse,tendency!,Const,Duplicated(state_like(s),seed),
                    Duplicated(w,workspace(m,s)),Const(m),Duplicated(s,bar))
    nothing
end

"""Recompute the RK stages from the input checkpoint, then propagate a terminal
sensitivity back through them in reverse order. No per-column AD tape crosses
a stage boundary."""
function reverse_step(m,s,dt,seed)
    scratch = rk_workspace(m,s)
    dynamic = state_like(s)
    rk4!(dynamic,scratch,m,s,dt)
    if get(m,:condensation,false)
        seed = deepcopy(seed)
        Enzyme.autodiff(Reverse,condense!,Const,Duplicated(dynamic,seed),Const(m))
    end
    bar = deepcopy(seed)
    bars = ntuple(_ -> state_like(s),4)
    for j in 1:4, name in keys(s)
        bars[j][name] .= (dt*(j in (1,4) ? 1 : 2)/6) .* seed[name]
    end
    for j in 4:-1:2
        weight = j == 4 ? dt : dt/2
        for name in keys(s)
            scratch.tmp[name] .= s[name] .+ weight .* scratch.stages[j-1][name]
        end
        b = state_like(s)
        reverse_tendency!(b,bars[j],m,scratch.tmp)
        for name in keys(s)
            bar[name] .+= b[name]
            bars[j-1][name] .+= weight .* b[name]
        end
    end
    reverse_tendency!(bar,bars[1],m,s)
    bar
end
end

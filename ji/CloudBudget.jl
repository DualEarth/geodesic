# One inventory per physics boundary. The auxiliary cumulus path affects the
# image but is never added to the prognostic total-water or energy budgets.
function column_inventory(i,_,m,x,y)
    @inbounds begin
        p = x.ps[i]
        ex = (p/pref)^κ
        vapor,cloud,heat,fall = 0.0,0.0,0.0,0.0
        for k in eachindex(m.ds)
            dm = p*m.ds[k]/gravity
            vapor += x.q[i,k]*dm
            cloud += x.qc[i,k]*dm
            haskey(x,:fall) && (fall += x.fall[i,k])
            heat += x.θ[i,k]*ex*m.factor[k]*dm*cp
        end
        y.vapor[i] = vapor
        y.cloud[i] = cloud
        y.enthalpy[i] = heat+lv*vapor
        haskey(x,:fall) && (y.transfer[i] = fall)
        if haskey(x,:deficit)
            y.clip[i] = -p*(x.deficit[i,end]+x.deficit_cloud[i,end])/gravity
        end
    end
    nothing
end

# Use a constant-memory transpose. Differentiating the dynamic reduction
# with a per-thread reverse tape can exhaust the device heap at N32.
function inventory_transpose(i,_,m,dx,dy)
    @inbounds begin
        x = m.state
        p = x.ps[i]
        ex = (p/pref)^κ
        dh = dy.enthalpy[i]
        dv = dy.vapor[i]+lv*dh
        dc = dy.cloud[i]
        dp = 0.0
        for k in eachindex(m.ds)
            scale = m.ds[k]/gravity
            mass = p*scale
            temp = cp*ex*m.factor[k]*dh
            dx.θ[i,k] += mass*temp
            dx.q[i,k] += mass*dv
            dx.qc[i,k] += mass*dc
            dp += scale*(x.q[i,k]*dv+x.qc[i,k]*dc+(1+κ)*x.θ[i,k]*temp)
            haskey(x,:fall) && (dx.fall[i,k] += dy.transfer[i])
        end
        if haskey(x,:deficit)
            scale = -dy.clip[i]/gravity
            dx.deficit[i,end] += p*scale
            dx.deficit_cloud[i,end] += p*scale
            dp += scale*(x.deficit[i,end]+x.deficit_cloud[i,end])
        end
        dx.ps[i] += dp
    end
    nothing
end

"""Attach optional differentiable diagnostics to existing fields. No change to
the integration or checkpoint state. Units are kg/m² and J/m² of cp*T+Lv*q."""
function inventory_graph!(p,m,stages)
    factor = diff(m.σ.^(1+κ)) ./ ((1+κ).*m.ds)
    geo = (;ds=m.ds,factor)
    p.gpu && (geo = map(CuArray,geo))
    c = length(m.area)
    shape = (c,)
    map(stages) do s
        x = (;ps=s.ps,q=s.q,qc=s.qc,θ=s.θ)
        y = (;vapor=shape,cloud=shape,enthalpy=shape)
        if haskey(s,:fall)
            x = (;x...,fall=s.fall)
            y = (;y...,transfer=shape)
        end
        if haskey(s,:deficit)
            x = (;x...,deficit=s.deficit,deficit_cloud=s.deficit_cloud)
            y = (;y...,clip=shape)
        end
        out = op!(p,column_inventory,geo,x,y,c)
        rev = (;geo...,state=values_of(x))
        dx,dy = gradients(x),gradients(out)
        p.reverse[end] = if p.gpu
            () -> (@cuda threads=128 blocks=cld(c,128) device_forward(inventory_transpose,rev,dx,dy,c))
        else
            () -> cpu_loop(inventory_transpose,rev,dx,dy,c,1)
        end
        out
    end
end

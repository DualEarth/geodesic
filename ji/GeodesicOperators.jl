@inline mid(m,k) = (m.σ[k] + m.σ[k+1]) / 2
@inline Π(m,p,k) = (p / pref)^κ * (m.σ[k+1]^(1+κ) - m.σ[k]^(1+κ)) / ((1+κ)*m.ds[k])

function edge_mass(e,k,m,x,y)
    @inbounds y.flux[e,k] = (x.ps[m.cells[1,e]]+x.ps[m.cells[2,e]])*0.5*x.u[e,k]
    nothing
end

function divergence(i,k,m,x,y)
    d = 0.0
    @inbounds @stencil for l in 1:6
        if l <= m.degree[i]
            e = m.edges[l,i]
            d += m.sign[l,i] * m.dv[e] * x.u[e,k]
        end
    end
    @inbounds y.div[i,k] = d/m.area[i]
    nothing
end

function continuity(i,_,m,x,y)
    total = 0.0
    @inbounds for k in 1:length(m.ds)
        total += m.ds[k]*x.div[i,k]
    end
    @inbounds begin
        y.ps[i] = -total
        y.v[i,1] = 0.0
        accum = 0.0
        for k in 1:length(m.ds)-1
            accum += m.ds[k]*x.div[i,k]
            y.v[i,k+1] = m.σ[k+1]*total - accum
        end
        y.v[i,length(m.ds)+1] = 0.0
    end
    nothing
end

function continuity_transpose(i,_,m,x,y)
    @inbounds begin
        total = -x.ps[i]
        for k in 2:length(m.ds)
            total += m.σ[k]*x.v[i,k]
        end
        prefix = 0.0
        for k in length(m.ds):-1:1
            y.div[i,k] += (total-prefix)*m.ds[k]
            prefix += x.v[i,k]
        end
    end
    nothing
end

function thermodynamics(i,k,m,x,y)
    @inbounds begin
        ex = Π(m,x.ps[i],k)
        virtual = x.θ[i,k]*(1 + 0.608*x.q[i,k] - x.qc[i,k])
        lower = (x.ps[i]*m.σ[k+1]/pref)^κ
        upper = k == 1 ? 0.0 : (x.ps[i]*m.σ[k]/pref)^κ
        y.lower[i,k] = cp*virtual*(lower-ex)
        y.upper[i,k] = cp*virtual*(ex-upper)
        y.temp[i,k] = virtual*ex
        y.weight[i,k] = k == length(m.ds) ? 0.0 : (lower-ex)/(Π(m,x.ps[i],k+1)-ex)
    end
    nothing
end

function hydrostatic(i,_,m,x,y)
    @inbounds begin
        phi = m.terrain[i]
        for k in length(m.ds):-1:1
            phi += x.lower[i,k]
            y.phi[i,k] = phi
            phi += x.upper[i,k]
        end
    end
    nothing
end

function hydrostatic_transpose(i,_,m,x,y)
    total = 0.0
    @inbounds for k in 1:length(m.ds)
        y.upper[i,k] += total
        total += x.phi[i,k]
        y.lower[i,k] += total
    end
    nothing
end

function bernoulli(i,k,m,x,y)
    energy = 0.0
    @inbounds @stencil for l in 1:6
        if l <= m.degree[i]
            e = m.edges[l,i]
            energy += 0.25*m.dc[e]*m.dv[e]*x.u[e,k]^2
        end
    end
    @inbounds y.b[i,k] = x.phi[i,k] + energy/m.area[i]
    nothing
end

function potential_vorticity(v,k,m,x,y)
    pressure, curl = 0.0,0.0
    @inbounds @stencil for j in 1:3
        e = m.vertex_edges[j,v]
        curl += m.vertex_sign[j,v]*m.dc[e]*x.u[e,k]
        pressure += m.kites[j,v]*x.ps[m.vertex_cells[j,v]]
    end
    @inbounds y.pv[v,k] = (curl/m.triangle[v]+m.f[v])/(pressure/m.triangle[v])
    nothing
end

@inline function face_pv(m,pv,e,k)
    @inbounds (pv[m.vertices[1,e],k]+pv[m.vertices[2,e],k])/2
end

function momentum(e,k,m,x,y)
    @inbounds begin
        i,j = m.cells[1,e],m.cells[2,e]
        pv = face_pv(m,x.pv,e,k)
        transport = 0.0
        @stencil for l in 1:10
            if l <= m.edge_degree[e]
                a = m.edge_stencil[l,e]
                transport += m.weights[l,e]*m.dv[a]*x.flux[a,k]*(pv+face_pv(m,x.pv,a,k))/2
            end
        end
        pressure = R*0.5*(x.temp[i,k]+x.temp[j,k])*(log(x.ps[j])-log(x.ps[i]))
        lower = (x.v[i,k+1]+x.v[j,k+1])/2
        upper = (x.v[i,k]+x.v[j,k])/2
        lo = k == length(m.ds) ? 0.0 : (x.u[e,k]+x.u[e,k+1])/2
        hi = k == 1 ? 0.0 : (x.u[e,k]+x.u[e,k-1])/2
        vertical = (lower*lo-upper*hi-x.u[e,k]*(lower-upper))/(0.5*(x.ps[i]+x.ps[j])*m.ds[k])
        y.u[e,k] = (transport - (x.b[j,k]-x.b[i,k]) - pressure)/m.dc[e] - vertical
    end
    nothing
end

@inline function interface_value(x,w,i,k,flow,donor)
    @inbounds donor ? x[i,flow >= 0 ? k : k+1] : x[i,k]+w[i,k]*(x[i,k+1]-x[i,k])
end

function scalar_transport(i,k,m,x,y)
    @inbounds begin
        div = 0.0
        @stencil for l in 1:6
            if l <= m.degree[i]
                e = m.edges[l,i]
                a,b = m.cells[1,e],m.cells[2,e]
                flow = x.flux[e,k]
                face = m.donor ? x.field[flow>=0 ? a : b,k] : 0.5*(x.field[a,k]+x.field[b,k])
                div += m.sign[l,i]*flow*face*m.dv[e]
            end
        end
        below,above = x.v[i,k+1],x.v[i,k]
        lo = k==length(m.ds) ? 0.0 : interface_value(x.field,x.weight,i,k,below,m.donor)
        hi = k==1 ? 0.0 : interface_value(x.field,x.weight,i,k-1,above,m.donor)
        vertical = (below*lo-above*hi-x.field[i,k]*(below-above))/(x.ps[i]*m.ds[k])
        y.value[i,k] = -(div/m.area[i]-x.field[i,k]*x.div[i,k])/x.ps[i]-vertical
    end
    nothing
end

function pressure_work(i,k,m,x,y)
    @inbounds begin
        ω = mid(m,k)*(x.dp[i]+x.div[i,k]-x.ps[i]*x.d[i,k])+(x.v[i,k]+x.v[i,k+1])/2
        y.θ[i,k] = x.t[i,k] + κ*x.θ[i,k]*(0.608*x.q[i,k]-x.qc[i,k])*ω/(x.ps[i]*mid(m,k))
    end
    nothing
end

function rhs!(p,m,s,donor)
    c,e,v,k = length(m.area),length(m.dc),length(m.f),length(m.ds)
    ps,θ,u,q,qc = s
    flux = op!(p,edge_mass,m,(;ps,u),(;flux=(e,k)),e,k).flux
    div = op!(p,divergence,m,(;u=flux),(;div=(c,k)),c,k).div
    d = op!(p,divergence,m,(;u),(;div=(c,k)),c,k).div
    air = linear!(p,continuity,continuity_transpose,m,(;div),(;ps=(c,),v=(c,k+1)),c)
    heat = op!(p,thermodynamics,m,(;ps,θ,q,qc),
               (;lower=(c,k),upper=(c,k),temp=(c,k),weight=(c,k)),c,k)
    phi = linear!(p,hydrostatic,hydrostatic_transpose,m,(;lower=heat.lower,upper=heat.upper),(;phi=(c,k)),c).phi
    b = op!(p,bernoulli,m,(;phi,u),(;b=(c,k)),c,k).b
    pv = op!(p,potential_vorticity,m,(;ps,u),(;pv=(v,k)),v,k).pv
    du = op!(p,momentum,m,(;ps,u,b,flux,pv,v=air.v,temp=heat.temp),(;u=(e,k)),e,k).u
    advect(field,donor) = op!(p,scalar_transport,(;m...,donor),
        (;field,flux,ps,div,v=air.v,weight=heat.weight),(;value=(c,k)),c,k).value
    t = advect(θ,false)
    dθ = op!(p,pressure_work,m,(;θ,ps,q,qc,t,dp=air.ps,div,d,v=air.v),(;θ=(c,k)),c,k).θ
    (;ps=air.ps,θ=dθ,u=du,q=advect(q,donor),qc=advect(qc,donor))
end

function stage(i,_,dt,x,y)
    @inbounds y.a[i] = x.a[i] + dt*x.b[i]
    nothing
end

function combine(i,_,dt,x,y)
    @inbounds y.a[i] = x.a[i] + (dt/6)*(x.b[i]+2*x.c[i]+2*x.d[i]+x.e[i])
    nothing
end

function rk4_graph!(p,m,s,dt,donor)
    trial(rhs,weight) = map(s,rhs) do a,b
        op!(p,stage,weight,(;a,b),(;a=size(a.value)),length(a.value)).a
    end
    k1 = rhs!(p,m,s,donor)
    k2 = rhs!(p,m,trial(k1,dt/2),donor)
    k3 = rhs!(p,m,trial(k2,dt/2),donor)
    k4 = rhs!(p,m,trial(k3,dt),donor)
    map(s,k1,k2,k3,k4) do a,b,c,d,e
        op!(p,combine,dt,(;a,b,c,d,e),(;a=size(a.value)),length(a.value)).a
    end
end

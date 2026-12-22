module SigmaDynamics

export tendency!, workspace, state_like, rk4!, rk_workspace, condense!, atmospheric_step!

const R = 287.06
const cp = 1003.5
const κ = R/cp
const pref = 101325.0

include("Condensation.jl")

function atmospheric_step!(out,scratch,m,s,dt)
    rk4!(out,scratch,m,s,dt)
    get(m,:condensation,false) && condense!(out,m)
    nothing
end

function read_sigma(path; reference=false)
    open(path) do io
        ints(dims...) = read!(io,Array{Int32}(undef,dims...))
        reals(dims...) = read!(io,Array{Float64}(undef,dims...))
        c,e,v,k = ints(4)
        cells, edges, sign, degree = ints(2,e),ints(6,c),ints(6,c),ints(c)
        vertices, vertex_cells, vertex_edges, vertex_sign = ints(2,e),ints(3,v),ints(3,v),ints(3,v)
        edge_degree, edge_stencil = ints(e),ints(10,e)
        σ=reals(k+1)
        m=(;cells,edges,sign,degree,vertices,vertex_cells,vertex_edges,vertex_sign,
           edge_degree,edge_stencil,σ,ds=diff(σ),terrain=reals(c),area=reals(c),
           dc=reals(e),dv=reals(e),f=reals(v),triangle=reals(v),kites=reals(3,v),weights=reals(10,e))
        state()=(ps=reals(c),θ=reals(c,k),u=reals(e,k),q=reals(c,k),qc=reals(c,k))
        result = reference ? (m,state(),state(),state()) : (m,state())
        @assert eof(io)
        result
    end
end

"""Preallocated fields for the centered, inviscid geodesic σ equations.
Cell and edge indices are contiguous within a layer. Geometry is immutable
during a step. A separate workspace is required for each concurrent solve."""
function workspace(grid, state)
    c,k = size(state.θ)
    e = size(state.u,1)
    v = length(grid.f)
    T = eltype(state.θ)
    cell() = zeros(T,c,k)
    face() = zeros(T,e,k)
    (; flux=face(), div=cell(), geopotential=cell(), ex=cell(), lower=cell(),
       θv=cell(), weight=cell(), vertical=zeros(T,c,k+1), vertex_pressure=zeros(T,v),
       pv=zeros(T,v,k), edge_pv=face(), bernoulli=cell())
end

state_like(s) = map(zero,s)
rk_workspace(m,s) = (work=workspace(m,s),tmp=state_like(s),stages=ntuple(_ -> state_like(s),4))

function continuity!(out, w, m, s)
    c,kmax = size(s.θ)
    for k in 1:kmax, e in axes(s.u,1)
        i,j = m.cells[1,e],m.cells[2,e]
        w.flux[e,k] = 0.5 * (s.ps[i]+s.ps[j])*s.u[e,k]
    end
    for i in 1:c
        accum = zero(eltype(s.ps))
        for k in 1:kmax
            flux = zero(accum)
            for l in 1:m.degree[i]
                e=m.edges[l,i]
                flux += m.sign[l,i]*w.flux[e,k]*m.dv[e]
            end
            w.div[i,k]=flux/m.area[i]
            accum += m.ds[k]*w.div[i,k]
            w.vertical[i,k+1] = -accum
        end
        out.ps[i] = -accum
        w.vertical[i,1] = 0
        for k in 2:kmax
            w.vertical[i,k] += m.σ[k]*accum
        end
        w.vertical[i,kmax+1] = 0
    end
    nothing
end

function hydrostatic!(w,m,s)
    c,kmax = size(s.θ)
    for i in 1:c
        for k in 1:kmax
            bottom=(s.ps[i]*m.σ[k+1]/pref)^κ
            top = k==1 ? zero(bottom) : w.lower[i,k-1]
            w.lower[i,k] = bottom
            w.ex[i,k] = (bottom*m.σ[k+1]-top*m.σ[k])/((1+κ)*m.ds[k])
            w.θv[i,k] = s.θ[i,k]*(1 + 0.608*s.q[i,k] - s.qc[i,k])
        end
        w.geopotential[i,kmax] = m.terrain[i] + cp*w.θv[i,kmax]*(w.lower[i,kmax]-w.ex[i,kmax])
        for k in kmax-1:-1:1
            w.weight[i,k] = (w.lower[i,k]-w.ex[i,k])/(w.ex[i,k+1]-w.ex[i,k])
            w.geopotential[i,k] = w.geopotential[i,k+1] +
                cp*w.θv[i,k+1]*(w.ex[i,k+1]-w.lower[i,k]) +
                cp*w.θv[i,k]*(w.lower[i,k]-w.ex[i,k])
        end
    end
    nothing
end

@inline interface(x,w,i,k) = x[i,k]+w.weight[i,k]*(x[i,k+1]-x[i,k])

function transport!(dx,x,w,m,s,upwind=false)
    c,kmax = size(x)
    for k in 1:kmax, i in 1:c
        div = zero(eltype(x))
        for l in 1:m.degree[i]
            e = m.edges[l,i]
            a,b = m.cells[1,e],m.cells[2,e]
            flow = w.flux[e,k]
            f = upwind ? flow*(flow >= 0 ? x[a,k] : x[b,k]) : flow*0.5*(x[a,k]+x[b,k])
            div += m.sign[l,i]*f*m.dv[e]
        end
        below,above = w.vertical[i,k+1], w.vertical[i,k]
        lo = k==kmax ? zero(div) : upwind ? x[i,below>=0 ? k : k+1] : interface(x,w,i,k)
        hi = k==1 ? zero(div) : upwind ? x[i,above>=0 ? k-1 : k] : interface(x,w,i,k-1)
        vertical = (below*lo - above*hi - x[i,k]*(below-above))/(s.ps[i]*m.ds[k])
        dx[i,k] = -(div/m.area[i]-x[i,k]*w.div[i,k])/s.ps[i] - vertical
    end
    nothing
end

function virtual_work!(out,w,m,s)
    for k in axes(s.θ,2), i in axes(s.θ,1)
        d = zero(eltype(s.θ))
        for l in 1:m.degree[i]
            e=m.edges[l,i]
            d += m.sign[l,i]*s.u[e,k]*m.dv[e]
        end
        mid = (m.σ[k]+m.σ[k+1])/2
        ω = mid*(out.ps[i]+w.div[i,k]-s.ps[i]*d/m.area[i]) +
            (w.vertical[i,k]+w.vertical[i,k+1])/2
        out.θ[i,k] += κ*s.θ[i,k]*(0.608*s.q[i,k]-s.qc[i,k])*ω/(s.ps[i]*mid)
    end
    nothing
end

function vorticity!(w,m,s)
    for v in eachindex(m.f)
        pressure = zero(eltype(s.ps))
        for j in 1:3
            pressure += m.kites[j,v]*s.ps[m.vertex_cells[j,v]]
        end
        w.vertex_pressure[v]=pressure/m.triangle[v]
    end
    for k in axes(s.u,2)
        for v in eachindex(m.f)
            curl = zero(eltype(s.ps))
            for j in 1:3
                e = m.vertex_edges[j,v]
                curl += m.vertex_sign[j,v]*s.u[e,k]*m.dc[e]
            end
            w.pv[v,k] = (curl/m.triangle[v]+m.f[v])/w.vertex_pressure[v]
        end
        for e in axes(s.u,1)
            w.edge_pv[e,k] = (w.pv[m.vertices[1,e],k]+w.pv[m.vertices[2,e],k])/2
        end
    end
    nothing
end

function momentum!(out,w,m,s)
    kmax = size(s.θ,2)
    for k in 1:kmax
        for i in eachindex(s.ps)
            kinetic = zero(eltype(s.ps))
            for l in 1:m.degree[i]
                e = m.edges[l,i]
                kinetic += 0.25*m.dc[e]*m.dv[e]*s.u[e,k]^2
            end
            w.bernoulli[i,k] = w.geopotential[i,k] + kinetic/m.area[i]
        end
        for e in axes(s.u,1)
            i,j = m.cells[1,e],m.cells[2,e]
            transport = zero(eltype(s.ps))
            for l in 1:m.edge_degree[e]
                other = m.edge_stencil[l,e]
                transport += m.weights[l,e]*m.dv[other]*w.flux[other,k]*
                    (w.edge_pv[e,k]+w.edge_pv[other,k])/2
            end
            pressure = R*0.5*(w.θv[i,k]*w.ex[i,k]+w.θv[j,k]*w.ex[j,k])*
                       (log(s.ps[j])-log(s.ps[i]))/m.dc[e]
            lower = (w.vertical[i,k+1]+w.vertical[j,k+1])/2
            upper = (w.vertical[i,k]+w.vertical[j,k])/2
            lo = k==kmax ? zero(transport) : (s.u[e,k]+s.u[e,k+1])/2
            hi = k==1 ? zero(transport) : (s.u[e,k]+s.u[e,k-1])/2
            vertical = (lower*lo-upper*hi-s.u[e,k]*(lower-upper))/(0.5*(s.ps[i]+s.ps[j])*m.ds[k])
            out.u[e,k] = transport/m.dc[e] - (w.bernoulli[j,k]-w.bernoulli[i,k])/m.dc[e] -
                         pressure - vertical
        end
    end
    nothing
end

function tendency!(out,w,m,s)
    continuity!(out,w,m,s)
    hydrostatic!(w,m,s)
    transport!(out.θ,s.θ,w,m,s)
    donor = get(m,:donor,false)
    transport!(out.q,s.q,w,m,s,donor)
    transport!(out.qc,s.qc,w,m,s,donor)
    virtual_work!(out,w,m,s)
    vorticity!(w,m,s)
    momentum!(out,w,m,s)
    nothing
end

"""Classical RK4 for one dynamics step. Input and output must be distinct."""
function rk4!(out,scratch,m,s,dt)
    k1,k2,k3,k4=scratch.stages
    tmp=scratch.tmp
    tendency!(k1,scratch.work,m,s)
    for (prev,next,weight) in ((k1,k2,0.5),(k2,k3,0.5),(k3,k4,1.0))
        for name in keys(s)
            @. tmp[name] = s[name] + (dt*weight)*prev[name]
        end
        tendency!(next,scratch.work,m,tmp)
    end
    for name in keys(s)
        @. out[name] = s[name] + (dt/6)*(k1[name]+2*k2[name]+2*k3[name]+k4[name])
    end
    nothing
end
end

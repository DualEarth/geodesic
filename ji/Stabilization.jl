function read_geometry(path,m)
    c,e,k = length(m.area),length(m.dc),length(m.ds)
    open(path) do io
        ints(dims...) = read!(io,Array{Int32}(undef,dims...))
        reals(dims...) = read!(io,Array{Float64}(undef,dims...))
        bands = Int(read(io,Int32))
        2 <= bands <= c || error("Invalid band count")
        g = (;bands,order=ints(c),start=ints(bands+1),band=ints(e),east= reals(6,c),
             north=reals(6,c),share=reals(e),edge_east=reals(e),edge_north=reals(e),
             rates=reals(k),friction=reals(k),land=ints(c),ice=reals(c))
        eof(io) || error("Wrong grid size")
        g
    end
end

function scalar_laplacian(i,k,m,x,y)
    total = 0.0
    @inbounds @stencil for l in 1:6
        if l <= m.degree[i]
            e = m.edges[l,i]
            j = m.cells[1,e] == i ? m.cells[2,e] : m.cells[1,e]
            flux = (x.a[j,k]-x.a[i,k])*m.dv[e]/m.dc[e]
            total += m.weighted ? 0.5*(x.ps[i]+x.ps[j])*flux : flux
        end
    end
    @inbounds y.a[i,k] = total/m.area[i]
    nothing
end

function scale_field(i,k,m,x,y)
    @inbounds y.a[i,k] = x.a[i,k]*(m.temp ? Π(m,x.ps[i],k) : x.ps[i])
    nothing
end

function unscale(i,k,m,x,y)
    @inbounds begin
        scale = m.temp ? x.ps[i]*Π(m,x.ps[i],k) : x.ps[i]
        y.a[i,k] = x.a[i,k] - m.coeff*x.lap[i,k]/scale
    end
    nothing
end

function curl(v,k,m,x,y)
    total = 0.0
    @inbounds @stencil for j in 1:3
        e = m.vertex_edges[j,v]
        total += m.vertex_sign[j,v]*x.u[e,k]*m.dc[e]
    end
    @inbounds y.vort[v,k] = total/m.triangle[v]
    nothing
end

function velocity_lap(e,k,m,x,y)
    @inbounds y.u[e,k] = (x.div[m.cells[2,e],k]-x.div[m.cells[1,e],k])/m.dc[e] -
                          (x.vort[m.vertices[2,e],k]-x.vort[m.vertices[1,e],k])/m.dv[e]
    nothing
end

function grad_div(e,k,m,x,y)
    @inbounds y.u[e,k] = x.u[e,k] + m.step*(x.d[m.cells[2,e],k]-x.d[m.cells[1,e],k])/m.dc[e]
    nothing
end

function band_component(j,k,m,x,y)
    east,north = 0.0,0.0
    @inbounds i = m.order[j]
    @inbounds @stencil for l in 1:6
        if l <= m.degree[i]
            u = x.u[m.edges[l,i],k]
            east += m.east[l,i]*u
            north += m.north[l,i]*u
        end
    end
    @inbounds y.east[j,k],y.north[j,k] = east,north
    nothing
end

function band_mean(b,k,m,x,y)
    east,north = 0.0,0.0
    @inbounds for j in m.start[b]:m.start[b+1]-1
        east += x.east[j,k]
        north += x.north[j,k]
    end
    @inbounds y.east[b,k],y.north[b,k] = east,north
    nothing
end

function band_transpose(b,k,m,x,y)
    @inbounds for j in m.start[b]:m.start[b+1]-1
        y.east[j,k] += x.east[b,k]
        y.north[j,k] += x.north[b,k]
    end
    nothing
end

function damp_eddies(e,k,m,x,y)
    @inbounds begin
        if m.rates[k] > 0 || m.friction[k] > 0
            b,s = m.band[e],m.share[e]
            east = (1-s)*x.east[b,k]+s*x.east[b+1,k]
            north = (1-s)*x.north[b,k]+s*x.north[b+1,k]
            mean = east*m.edge_east[e]+north*m.edge_north[e]
            y.u[e,k] = mean/(1 + m.dt*m.friction[k]) + (x.u[e,k]-mean)/(1 + m.dt*m.rates[k])
        else
            y.u[e,k] = x.u[e,k]
        end
    end
    nothing
end

"""Split fourth-order scalar and vector diffusion, sigma-surface divergence
damping, and latitude-band eddy and zonal-mean upper sponge."""
function stabilize!(p,m,g,s,dt)
    c,e,v,k = length(m.area),length(m.dc),length(m.f),length(m.ds)
    spacing = sum(m.dc)/e
    coeff = dt*(spacing/π)^4/10800
    ps = s.ps
    function smooth(a,temp)
        shapes = (;a=(c,k))
        field = op!(p,scale_field,(;m...,temp),(;a,ps),shapes,c,k)
        for weighted in (false,temp)
            field = op!(p,scalar_laplacian,(;m...,weighted),(;a=field.a,ps),shapes,c,k)
        end
        op!(p,unscale,(;m...,temp,coeff),(;a,ps,lap=field.a),shapes,c,k).a
    end
    div(u) = op!(p,divergence,m,(;u),(;div=(c,k)),c,k).div
    function lap(u)
        vort = op!(p,curl,m,(;u),(;vort=(v,k)),v,k).vort
        op!(p,velocity_lap,m,(;div=div(u),vort),(;u=(e,k)),e,k).u
    end
    biharmonic = lap(lap(s.u))
    u = op!(p,stage,-coeff,(;a=s.u,b=biharmonic),(;a=(e,k)),e*k).a
    u = op!(p,grad_div,(;m...,step=0.03*spacing^2),(;u,d=div(u)),(;u=(e,k)),e,k).u
    bands = g.bands
    geo = (;g...,dt,edges=m.edges,degree=m.degree)
    parts = op!(p,band_component,geo,(;u),(;east=(c,k),north=(c,k)),c,k)
    means = linear!(p,band_mean,band_transpose,geo,parts,(;east=(bands,k),north=(bands,k)),bands,k)
    wind = op!(p,damp_eddies,geo,(;u,means...),(;u=(e,k)),e,k).u
    (;ps,θ=smooth(s.θ,true),u=wind,q=smooth(s.q,false),qc=smooth(s.qc,false))
end

function read_boundary(path,m;ps=nothing)
    c,e = length(m.area),length(m.dc)
    open(path) do io
        reals(dims...) = read!(io,Array{Float64}(undef,dims...))
        normal,skin,depth,buoyancy = reals(3,e),reals(c),reals(c),reals(c)
        top,regime,gate = reals(c),reals(c),reals(c)
        stability = argmin(abs.((m.σ[1:end-1]+m.σ[2:end])/2 .- 0.7))
        b = (;normal,skin,depth,buoyancy,top,regime,stability,opening=clamp.((0.6 .- gate)./0.1,0.0,1.0))
        eof(io) || error("Unexpected boundary fields")
        if !isnothing(ps)
            for i in eachindex(ps)
                # A cold start has no stored mixing depth. Use the thickness
                # of the 50 hPa plume source at the initial skin temperature.
                if b.depth[i] <= 0
                    b.depth[i] = R*b.skin[i]/gravity*log(ps[i]/(ps[i]-5000))
                end
            end
        end
        b
    end
end

"""Bulk exchange over fixed-temperature open water. Surface wetness and
land heat storage require a prognostic land model and stay disabled here."""
function air_sea(i,k,m,x,y)
    @inbounds begin
        t,q = x.θ[i,k],x.q[i,k]
        if k == length(m.ds)
            b = m.buoyancy[i]
            evaporation,sensible = 0.0,0.0
            if m.exchange && m.land[i] == 0 && m.skin[i] > 271.35
                a,d,z = 0.0,0.0,0.0
                @stencil for l in 1:6
                    if l <= m.degree[i]
                        e = m.edges[l,i]
                        w = 0.5*m.dc[e]*m.dv[e]*x.u[e,k]/m.area[i]
                        a += w*m.normal[1,e]
                        d += w*m.normal[2,e]
                        z += w*m.normal[3,e]
                    end
                end
                speed = sqrt(max(9.0,a*a+d*d+z*z))
                ps = x.ps[i]
                ex = Π(m,ps,k)
                T = t*ex
                density = ps*mid(m,k)/(R*T)
                mass = ps*m.ds[k]/gravity
                exchange = min(1.2e-3*density*speed,mass/m.dt)
                es = 611.2*exp(17.67*(m.skin[i]-273.15)/(m.skin[i]-29.65))
                qsat = 0.622*es/(ps-0.378*es)
                evaporation = max(0.0,exchange*(qsat-q))
                sensible = exchange*(m.skin[i]-T)
                b = gravity/t*(sensible/(density*ex)+0.61*t*evaporation/density)
                q += evaporation*m.dt/mass
                t += sensible*m.dt/(mass*ex)
            end
            y.buoyancy[i] = b
            y.evaporation[i] = evaporation*m.dt
            y.sensible[i] = cp*sensible*m.dt
        end
        y.q[i,k],y.θ[i,k] = q,t
    end
    nothing
end

function exchange!(p,m,g,b,s,dt,exchange)
    c,k = size(s.θ.value)
    fields = (;ps=s.ps,u=s.u,q=s.q,θ=s.θ)
    out = op!(p,air_sea,(;m...,b...,land=g.land,dt,exchange),fields,
              (;q=(c,k),θ=(c,k),buoyancy=(c,),evaporation=(c,),sensible=(c,)),c,k)
    (;s...,q=out.q,θ=out.θ),out.buoyancy,out.evaporation,out.sensible
end

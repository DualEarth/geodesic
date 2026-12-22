function rising_wind(e,r,m,x,y)
    @inbounds begin
        K = length(m.ds)
        k = K-r+1
        a,b = m.cells[1,e],m.cells[2,e]
        source = min(x.rate[a]>0 ? x.source[a,1] : K+1.0,x.rate[b]>0 ? x.source[b,1] : K+1.0)
        up = 0.5*(x.rate[a]*x.up[a,k]+x.rate[b]*x.up[b,k])
        keep = 0.5*((x.rate[a]>0 ? x.keep[a,k] : 1.0)+(x.rate[b]>0 ? x.keep[b,k] : 1.0))
        rise = k==K ? 0.0 : y.rise[e,k+1]
        mass = k==K ? 0.0 : y.mass[e,k+1]
        if k >= source
            if up > 0
                rise = (mass*rise + m.ds[k]*x.u[e,k])/(mass+m.ds[k])
                mass += m.ds[k]
            end
        else
            rise = x.u[e,k]+(rise-x.u[e,k])*keep
        end
        y.rise[e,k],y.mass[e,k] = rise,mass
        y.flux[e,k] = k==1 ? 0.0 : up*(rise-x.u[e,k-1])
    end
    nothing
end

function sinking_wind(e,k,m,x,y)
    @inbounds begin
        a,b = m.cells[1,e],m.cells[2,e]
        down = 0.5*(x.rate[a]*x.down[a,k]+x.rate[b]*x.down[b,k])
        if k > 1
            keep = 0.5*((x.rate[a]>0 ? x.keep[a,k-1] : 1.0)+(x.rate[b]>0 ? x.keep[b,k-1] : 1.0))
            sink = x.u[e,k-1]+(y.sink[e,k-1]-x.u[e,k-1])*keep
            y.sink[e,k] = sink
            y.flux[e,k] = x.flux[e,k]+down*(sink-x.u[e,k])
        else
            y.sink[e,k],y.flux[e,k] = 0.0,0.0
        end
    end
    nothing
end

function momentum_exchange(e,k,m,x,y)
    @inbounds begin
        a,b = m.cells[1,e],m.cells[2,e]
        mass = 0.5*(x.ps[a]+x.ps[b])*m.ds[k]/gravity
        lower = k==length(m.ds) ? 0.0 : x.flux[e,k+1]
        y.u[e,k] = x.u[e,k]+m.dt*(lower-x.flux[e,k])/mass
    end
    nothing
end

function deep_graph!(p,m,g,s,moist,shallow,dt,phi,upper,env,b,history)
    c,k = size(s.q.value)
    e = size(s.u.value,1)
    z = (c,k)
    ps,u = s.ps,s.u
    geo = (;ds=m.ds,σ=m.σ,terrain=m.terrain,area=m.area,land=g.land,opening=b.opening,dt,surface=true)
    src = op!(p,source_layers,geo,(;ps,phi,upper,static=env.static,water=env.water),
              (;heat=z,water=z,source=z),c,k;column=true)
    dep = op!(p,departure,geo,(;ps,phi,src...),(;lcl=(c,),temp=(c,)),c)
    source = src.source
    air = (;ps,phi,upper,θ=moist.θ,q=moist.q,env...,source,cumulative=src.water,heat=src.heat,lcl=dep.lcl)
    classification = op!(p,classify,geo,air,(;deep=(c,)),c)
    # The active set is frozen for each pullback.
    p.reverse[end] = () -> nothing
    plume = op!(p,deep_ascent,geo,(;air...,deep=classification.deep),
        (;s=z,w=z,w2=z,guess=z,cin=z,top=z,ratio=z,base=z,ref=z,b=z,cloudy=z,
          ice=z,rain=z,keep=z,pcape=z,thickness=z,weighted=z,liquid=z),c,k;column=true)
    top,base,ratio = plume.top,plume.base,plume.ratio
    start = op!(p,draft_origin,geo,(;top,base,static=env.static,water=env.water,rain=plume.rain),
                (;start=(c,)),c).start
    p.reverse[end] = () -> nothing
    draft = op!(p,descend,geo,(;ps,top,base,start,θ=moist.θ,phi,upper,static=env.static,
        water=env.water,ratio,rain=plume.rain,ice=plume.ice),
        (;energy=z,water=z,flux=z,atbase=z,share=z,produced=z,taken=z,flying=z,frozen=z,
          take=z,keep=z),c,k;column=true)
    flux = op!(p,deep_flux,geo,(;top,ratio,s=plume.s,w=plume.w,static=env.static,water=env.water,
        draft=draft.flux,share=draft.share,energy=draft.energy,draftq=draft.water),
        (;up=z,down=z,h=z,w=z),c,k)
    budget = op!(p,plume_budget,geo,(;ps,source,virtual=env.virtual,top,moist...,flux...,
        rain=plume.rain,frozen=draft.frozen,take=draft.take,share=draft.share),
        (;consumption=z,courant=z,dS=z,dQ=z,net=z),c,k;column=true)
    forcing = isempty(history) ? (;) : op!(p,boundary_forcing,(;m...,normal=b.normal,dt),
        (;u,ps,base,virtual=env.virtual,previous=history.previous),(;forcing=z,wind=z,mass=z),c,k;column=true)
    rate = op!(p,plume_strength,geo,(;ps,top,source,base,phi,upper,forcing...,consumption=budget.consumption,courant=budget.courant,
        cloudy=plume.cloudy,thickness=plume.thickness,weighted=plume.weighted,cin=plume.cin,
        pcape=plume.pcape),(;rate=(c,)),c).rate
    adapted = op!(p,deep_adjust,geo,(;θ=shallow.θ,q=shallow.q,qc=shallow.qc,shallow=shallow.active,
        cover=shallow.cover,path=shallow.path,liquid=plume.liquid,w2=plume.w2,up=flux.up,
        initial=moist.θ,vapor=moist.q,cloud=moist.qc,ps,rate,top,base,dS=budget.dS,dQ=budget.dQ,
        net=budget.net,frozen=draft.frozen),
        (;θ=z,q=z,qc=z,active=z,fall=z,frozen=z,reserve=z,below=z,cover=z,path=z),c,k;column=true)
    edge = (;cells=m.cells,ds=m.ds,dt)
    a = (e,k)
    up = op!(p,rising_wind,edge,(;u,rate,source,up=flux.up,keep=plume.keep),
             (;flux=a,rise=a,mass=a),e,k;column=true)
    down = op!(p,sinking_wind,edge,(;u,rate,flux=up.flux,down=flux.down,keep=draft.keep),
               (;sink=a,flux=a),e,k;column=true)
    wind = op!(p,momentum_exchange,edge,(;u,ps,flux=down.flux),(;u=a),e,k).u
    adapted,wind
end

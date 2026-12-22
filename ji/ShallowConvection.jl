"""Mixed-phase parcel temperature at fixed liquid-ice static energy.
Use four Newton updates, with the same slope convention as WebGCM."""
@inline function parcel_state(s,w,phi,p,guess)
    dry = (s-phi)/cp
    if w <= first(cloud_saturation(dry,p))
        return dry,0.0
    end
    target = s-phi+lv*w
    t = max(dry,guess)
    @stencil for iter in 1:4
        qs,slope = cloud_saturation(t,p)
        u = clamp(1-(t-235.15)/38,0.0,1.0)
        ice = u^2.2
        latent = 3.34e5
        derivative = 0 < ice < 1 ? latent*(2.2/38)*u^1.2*(w-qs) : 0.0
        t -= (cp*t + lv*qs - latent*ice*(w-qs) - target) /
             (cp + (lv+latent*ice)*slope + derivative)
    end
    t,max(0.0,w-first(cloud_saturation(t,p)))
end

@inline function lifting_level(t,q,p)
    if q <= 0
        return t,0.0
    end
    e = q*p/(0.622+0.378*q)
    logratio = log(e/611.2)
    dew = (273.15*17.67-29.65*logratio)/(17.67-logratio)
    if dew >= t
        return t,p
    end
    T = inv(1/(dew-56)+log(t/dew)/800)+56
    T,p*(T/t)^(1/κ)
end

function environment(i,k,m,x,y)
    @inbounds begin
        cloud = max(0.0,x.qc[i,k])
        q = max(0.0,x.q[i,k])
        t = x.θ[i,k]*Π(m,x.ps[i],k)
        y.static[i,k] = cp*t+x.phi[i,k]-lv*cloud
        y.water[i,k] = q+cloud
        y.virtual[i,k] = t*(1+0.608*q-cloud)
    end
    nothing
end

function source_layers(i,r,m,x,y)
    @inbounds begin
        K = length(m.ds)
        k = K-r+1
        mass = m.ds[k]
        heat = mass*x.static[i,k]
        water = mass*x.water[i,k]
        source = k
        if k < K
            p = x.ps[i]*mid(m,k)
            within = !haskey(m,:surface) && (x.phi[i,k+1]+x.upper[i,k+1]-m.terrain[i]) < gravity*m.depth[i]
            allowed = p > 70000 && (within || p >= x.ps[i]-5000)
            source = allowed && y.source[i,k+1] == k+1 ? k : unsafe_trunc(Int,y.source[i,k+1])
            heat += y.heat[i,k+1]
            water += y.water[i,k+1]
        end
        y.heat[i,k] = heat
        y.water[i,k] = water
        y.source[i,k] = source
    end
    nothing
end

function departure(i,_,m,x,y)
    @inbounds begin
        K = length(m.ds)
        source = unsafe_trunc(Int,x.source[i,1])
        mass = 1-m.σ[source]
        t = (x.heat[i,source]/mass-x.phi[i,K])/cp
        T,p = lifting_level(t,x.water[i,source]/mass,x.ps[i]*mid(m,K))
        y.lcl[i],y.temp[i] = p,T
    end
    nothing
end

@inline function overshoot(w2,work,depth,mix)
    if work >= 0
        return 1.0
    elseif w2 <= 0
        return 0.0
    end
    lift = -work/(3*depth)
    y = mix*w2/lift
    reach = mix > 0 ? (y>1e-3 ? log1p(y) : y*(1-0.5*y))/(2*mix) : w2/(2*lift)
    min(1.0,reach/depth)
end

"""Ascent follows the layer interfaces from the source to the 700 hPa cap.
The subcloud source has cumulative mass-weighted properties. The cloud
uses kinetic overshoot and entrainment inversely proportional to height."""
function ascent(i,r,m,x,y)
    @inbounds begin
        K = length(m.ds)
        k = K-r+1
        source = unsafe_trunc(Int,x.source[i,1])
        ps = x.ps[i]
        s,w,w2,guess,cin,share,top,ratio = 0.0,0.0,1.0,0.0,0.0,1.0,0.0,0.0
        cloudy = false
        liquid = 0.0
        if k >= source
            s = x.heat[i,k]/(1-m.σ[k])
            w = x.cumulative[i,k]/(1-m.σ[k])
            ratio = (1-m.σ[k])/(1-m.σ[source])
        elseif x.lcl[i] > 70000 && x.buoyancy[i] > 0
            top,cin,share = y.top[i,k+1],y.cin[i,k+1],y.share[i,k+1]
            cloudy = y.cloudy[i,k+1] > 0
            if top == 0 && ps*mid(m,k) <= 70000
                top = cloudy ? Float64(k+1) : -1.0
            elseif top == 0
                s,w,w2 = y.s[i,k+1],y.w[i,k+1],y.w2[i,k+1]
                lower = x.phi[i,k+1]+x.upper[i,k+1]
                depth = (x.phi[i,k]+x.upper[i,k]-lower)/gravity
                mixes = ps*m.σ[k+1] <= x.lcl[i]
                epsilon = mixes ? inv(max(1.0,(x.phi[i,k]-m.terrain[i])/gravity)) : 0.0
                keep = exp(-epsilon*(x.phi[i,k]-lower)/gravity)
                sm = x.static[i,k] + (s-x.static[i,k])*keep
                wm = x.water[i,k] + (w-x.water[i,k])*keep
                guess,liquid = parcel_state(sm,wm,x.phi[i,k],ps*mid(m,k),y.guess[i,k+1])
                work = R*(guess*(1+0.608*(wm-liquid)-liquid)-x.virtual[i,k])*m.ds[k]/mid(m,k)
                cloudy = cloudy || liquid > 0
                if cloudy
                    share = overshoot(w2,work,depth,epsilon)
                    if work <= 0 && share < 1
                        top = Float64(k)
                    end
                    f = 2*epsilon*depth
                    w2 = w2*exp(-f)+(2/3)*work*(f>0 ? -expm1(-f)/f : 1.0)
                else
                    cin += max(0.0,-work)
                end
                if top == 0
                    full = exp(-epsilon*depth)
                    s = x.static[i,k]+(s-x.static[i,k])*full
                    w = x.water[i,k]+(w-x.water[i,k])*full
                    ratio = y.ratio[i,k+1]*exp(mixes ? (2.5e-3-3e-3)*depth : 0.0)
                end
            end
        end
        y.s[i,k],y.w[i,k],y.w2[i,k],y.guess[i,k] = s,w,w2,guess
        y.cin[i,k],y.share[i,k],y.top[i,k],y.ratio[i,k] = cin,share,top,ratio
        y.cloudy[i,k] = cloudy ? 1.0 : 0.0
        y.liquid[i,k] = liquid
    end
    nothing
end

@inline function mass_ratio(i,k,x)
    @inbounds begin
        top = unsafe_trunc(Int,x.top[i,1])
        k <= top && return 0.0
        x.ratio[i,k]*(k == top+1 ? x.share[i,1] : 1.0)
    end
end

"""Suppress shallow cumulus when the diagnosed cloud base lies in a
boundary layer capped by a strong inversion. This is a discrete trigger."""
@inline function inversion_cap(i,K,m,x,gap)
    @inbounds begin
        q = x.q[i,K]
        q > 0 || return false
        ps = x.ps[i]
        low = x.θ[i,K]*Π(m,ps,K)
        tlcl,_ = lifting_level(low,q,ps*mid(m,K))
        base = max(0.0,cp*(low-tlcl)/gravity)
        gap >= base || return false
        k = m.stability
        t = 0.5*(low+x.θ[i,k]*Π(m,ps,k))
        qs = liquid_qs(t,85000.0)
        lapse = gravity/cp*(1+lv*qs/(R*t))/(1+lv^2*qs/(cp*(R/0.622)*t^2))
        depth = (x.phi[i,k]-x.phi[i,K])/gravity-base
        x.θ[i,k]-x.θ[i,K]-(gravity/cp-lapse)*depth > 7.0
    end
end

function limit_plume(i,k,m,x,y)
    @inbounds begin
        K = length(m.ds)
        top = unsafe_trunc(Int,x.top[i,1])
        base = k == 1 ? 0.0 : y.base[i,k-1]
        if top > 0 && k >= top
            if k == top
                gap = m.depth[i]-(x.phi[i,K]-m.terrain[i])/gravity
                if gap > 0 && x.buoyancy[i] > 0 && !inversion_cap(i,K,m,x,gap)
                    velocity = (x.buoyancy[i]*gap)^(1/3)
                    mass = x.ps[i]*(1-m.σ[unsafe_trunc(Int,x.source[i,1])])
                    strength = m.opening[i]*0.03*x.lcl[i]/(R*x.temp[i])*velocity*exp(-x.cin[i,1]/velocity^2)
                    base = min(strength,0.1*mass/(gravity*m.dt))
                    base = base > 1e-6 ? base : 0.0
                end
            end
            above = mass_ratio(i,k,x)
            below = k == K ? 0.0 : mass_ratio(i,k+1,x)
            limit = max(above,below)
            if limit > 0
                base = min(base,x.ps[i]*m.ds[k]/(gravity*m.dt*limit))
            end
        end
        y.base[i,k] = base
    end
    nothing
end

function convective_flux(i,k,m,x,y)
    @inbounds begin
        flux = x.base[i,length(m.ds)]*mass_ratio(i,k,x)
        y.heat[i,k] = k>1 ? flux*(x.s[i,k]-x.static[i,k-1]) : 0.0
        y.water[i,k] = k>1 ? flux*(x.w[i,k]-x.water[i,k-1]) : 0.0
        y.mass[i,k] = flux
    end
    nothing
end

function detrain(i,k,m,x,y)
    @inbounds begin
        K = length(m.ds)
        θ,q,qc = x.θ[i,k],x.q[i,k],x.qc[i,k]
        cover = 0.0
        if x.base[i,K] > 0
            ex = Π(m,x.ps[i],k)
            if k<K && k>=x.top[i,1] && x.liquid[i,k]>0
                cover = min(1.0,0.5*(x.mass[i,k]+x.mass[i,k+1])*R*θ*ex/(x.ps[i]*mid(m,k)))
            end
            per = gravity*m.dt/(x.ps[i]*m.ds[k])
            θ += ((k<K ? x.heat[i,k+1] : 0.0)-x.heat[i,k])*per/(cp*ex)
            q += ((k<K ? x.water[i,k+1] : 0.0)-x.water[i,k])*per
            θ,q,qc = adjust_phase(θ,q,qc,x.ps[i]*mid(m,k),ex,critical(mid(m,k)))
        end
        y.θ[i,k],y.q[i,k],y.qc[i,k] = θ,q,qc
        y.active[i,k] = x.base[i,K]>0 && k >= x.top[i,1] ? 1.0 : 0.0
        y.cover[i,k],y.path[i,k] = cover,cover*x.liquid[i,k]
    end
    nothing
end

function mix_clouds!(p,m,g,b,s,moist,dt,buoyancy,deep,history)
    c,k = size(s.q.value)
    sz = (c,k)
    ps = s.ps
    geo = (;ds=m.ds,σ=m.σ,terrain=m.terrain,depth=b.depth,opening=b.opening,stability=b.stability,dt)
    heat = op!(p,thermodynamics,m,(;ps,θ=s.θ,q=s.q,qc=s.qc),
               (;lower=sz,upper=sz,temp=sz,weight=sz),c,k)
    upper = heat.upper
    phi = linear!(p,hydrostatic,hydrostatic_transpose,m,(;lower=heat.lower,upper),(;phi=sz),c).phi
    env = op!(p,environment,geo,(;ps,phi,moist...),(;static=sz,water=sz,virtual=sz),c,k)
    source = op!(p,source_layers,geo,(;ps,phi,upper,static=env.static,water=env.water),
                 (;heat=sz,water=sz,source=sz),c,k;column=true)
    dep = op!(p,departure,geo,(;ps,phi,source...),(;lcl=(c,),temp=(c,)),c)
    plume = op!(p,ascent,geo,(;ps,phi,upper,buoyancy,lcl=dep.lcl,env...,source=source.source,
        heat=source.heat,cumulative=source.water),
        (;s=sz,w=sz,w2=sz,guess=sz,cin=sz,share=sz,top=sz,ratio=sz,cloudy=sz,liquid=sz),c,k;column=true)
    active = (;top=plume.top,share=plume.share,ratio=plume.ratio)
    base = op!(p,limit_plume,geo,(;ps,phi,buoyancy,θ=moist.θ,q=moist.q,dep...,source=source.source,active...,cin=plume.cin),
               (;base=sz),c,k;column=true).base
    flux = op!(p,convective_flux,geo,(;base,active...,s=plume.s,w=plume.w,static=env.static,water=env.water),
               (;heat=sz,water=sz,mass=sz),c,k)
    shallow = op!(p,detrain,geo,(;ps,base,top=plume.top,liquid=plume.liquid,moist...,flux...),
                  (;θ=sz,q=sz,qc=sz,active=sz,cover=sz,path=sz),c,k)
    mixed,u = deep ? deep_graph!(p,m,g,s,moist,shallow,dt,phi,upper,env,b,history) : (shallow,s.u)
    (;mixed...,phi),u
end

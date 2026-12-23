const fusion = 3.34e5
const drag = 1 + 1.875*0.506
@inline frozen(T) = (1 - clamp((T-235.15)/38,0.0,1.0))^2.2
@inline decay_average(x) = x > 0 ? -expm1(-x)/x : 1.0
@inline index(v) = unsafe_trunc(Int,v)

"""The 200 hPa test-parcel decision is discrete. No gradient passes
through the Boolean decision itself."""
function classify(i,_,m,x,y)
    @inbounds begin
        K = length(m.ds)
        source = index(x.source[i,1])
        ps = x.ps[i]
        s = x.heat[i,source]/(1-m.σ[source])
        w = x.cumulative[i,source]/(1-m.σ[source])
        ref = first(cloud_saturation(x.θ[i,K]*Π(m,ps,K),ps*mid(m,K)))
        w2,guess,base = 1.0,0.0,0.0
        deep = false
        if x.lcl[i] > ps*m.σ[2]
            for k in source-1:-1:2
                lower = x.phi[i,k+1]+x.upper[i,k+1]
                upper = x.phi[i,k]+x.upper[i,k]
                depth = (upper-lower)/gravity
                p = ps*mid(m,k)
                qs = first(cloud_saturation(x.θ[i,k]*Π(m,ps,k),p))
                epsilon = 0.4*1.75e-3*(qs/ref)^3
                half = exp(-epsilon*(x.phi[i,k]-lower)/gravity)
                sm = x.static[i,k]+(s-x.static[i,k])*half
                wm = x.water[i,k]+(w-x.water[i,k])*half
                guess,liquid = parcel_state(sm,wm,x.phi[i,k],p,guess)
                if base == 0 && liquid > 0
                    base = ps*m.σ[k+1]
                end
                virtual = guess*(1+0.608*(wm-liquid)-liquid)
                b = gravity*(virtual-x.virtual[i,k])/x.virtual[i,k]
                mix = drag*epsilon
                z = 2*mix*depth
                next = w2*exp(-z)+(2/3)*b*depth*decay_average(z)
                if next <= 0
                    if base > 0
                        reach = overshoot(w2,b*depth,depth,mix)
                        deep = base-ps*m.σ[k+1]*(m.σ[k]/m.σ[k+1])^reach > 20000
                    end
                    break
                end
                if base-ps*m.σ[k] > 20000
                    deep = true
                    break
                end
                w2 = next
                full = exp(-epsilon*depth)
                s = x.static[i,k]+(s-x.static[i,k])*full
                w = x.water[i,k]+(w-x.water[i,k])*full
                t,water = parcel_state(s,w,upper,ps*m.σ[k],guess)
                w -= 0.5*water
                s += (lv+fusion*frozen(t))*0.5*water
            end
        end
        y.deep[i] = deep ? 1.0 : 0.0
    end
    nothing
end

@inline function remove_condensate(T,cloud,w2,depth,land)
    threshold = land == 1 ? 5e-4 : 3e-4
    if cloud <= threshold
        return 0.0,0.0
    end
    ice = frozen(T)
    bf = T < 268.16 ? 1 + 0.5*sqrt(min(268.16-T,268.16-250.16)) : 1.0
    speed = min(10.0,max(1.0,sqrt(w2)))
    rate = 1.4e-3*(1.3*(1-ice)+ice)*bf/(0.75*speed)*(-expm1(-(cloud*bf/5e-4)^2))
    fall = -cloud*expm1(-rate*depth)
    fall,fall*ice
end

"""Entraining, precipitating updraft. Interface fluxes are normalized
to the mass flux at the top of the source layer."""
function deep_ascent(i,r,m,x,y)
    @inbounds begin
        K = length(m.ds)
        k = K-r+1
        source = index(x.source[i,1])
        ps = x.ps[i]
        s,w,w2,guess,cin,top,ratio,base,ref,b = ntuple(_->0.0,10)
        ice,rain,pcape,thickness,weighted,cloudy = ntuple(_->0.0,6)
        liquid = 0.0
        keep = 1.0
        if k >= source
            s = x.heat[i,k]/(1-m.σ[k])
            w = x.cumulative[i,k]/(1-m.σ[k])
            ratio = (1-m.σ[k])/(1-m.σ[source])
        elseif x.deep[i] > 0
            top,cin,base = y.top[i,k+1],y.cin[i,k+1],y.base[i,k+1]
            pcape,ref,cloudy = y.pcape[i,k+1],y.ref[i,k+1],y.cloudy[i,k+1]
            thickness,weighted = y.thickness[i,k+1],y.weighted[i,k+1]
            if top == 0 && k > 1
                s,w,w2 = y.s[i,k+1],y.w[i,k+1],y.w2[i,k+1]
                lower = x.phi[i,k+1]+x.upper[i,k+1]
                upper = x.phi[i,k]+x.upper[i,k]
                depth = (upper-lower)/gravity
                p = ps*mid(m,k)
                qs = first(cloud_saturation(x.θ[i,k]*Π(m,ps,k),p))
                rh = clamp(x.q[i,k]/qs,0.0,1.0)
                mixes = ps*m.σ[k+1] <= x.lcl[i]
                if mixes && base == 0
                    base,ref,w2 = Float64(k+1),qs,1.0
                end
                detr = mixes ? 0.75e-4*(1.6-rh) : 0.0
                eps = mixes && y.b[i,k+1]>0 ? 1.75e-3*(1.3-rh)*(qs/ref)^3 : 0.0
                half = exp(-eps*(x.phi[i,k]-lower)/gravity)
                sm = x.static[i,k]+(s-x.static[i,k])*half
                wm = x.water[i,k]+(w-x.water[i,k])*half
                guess,liquid = parcel_state(sm,wm,x.phi[i,k],p,y.guess[i,k+1])
                excess = guess*(1+0.608*(wm-liquid)-liquid)-x.virtual[i,k]
                work = R*excess*m.ds[k]/mid(m,k)
                b = gravity*excess/x.virtual[i,k]
                cloudy = cloudy>0 || liquid>0 ? 1.0 : 0.0
                cin += cloudy==0 ? max(0.0,-work) : 0.0
                previous = w2
                if mixes
                    z = 2*drag*(eps>0 ? eps : detr)*depth
                    w2 = previous*exp(-z)+(2/3)*b*depth*decay_average(z)
                    if w2 <= 0 || k == 2
                        top = Float64(k)
                        w2 = 0.0
                    end
                    thickness += depth
                    weighted += depth*sqrt(0.5*(previous+w2))
                end
                if top == 0
                    if cloudy>0 && work>0
                        pcape += work*p/(R*x.virtual[i,k])
                    end
                    keep = exp(-eps*depth)
                    s = x.static[i,k]+(s-x.static[i,k])*keep
                    w = x.water[i,k]+(w-x.water[i,k])*keep
                    ratio = y.ratio[i,k+1]
                    if mixes
                        t,cond = parcel_state(s,w,upper,ps*m.σ[k],guess)
                        rain,ice = remove_condensate(t,cond,w2,depth,m.land[i])
                        w -= rain
                        s += lv*rain+fusion*ice
                        ratio *= b>0 ? exp((eps-detr)*depth) :
                            exp(-detr*depth)*min(1.0,(1.6-rh)*sqrt(w2/previous))
                    end
                end
            end
        end
        y.s[i,k],y.w[i,k],y.w2[i,k],y.guess[i,k] = s,w,w2,guess
        y.cin[i,k],y.top[i,k],y.ratio[i,k],y.base[i,k] = cin,top,ratio,base
        y.ref[i,k],y.b[i,k],y.cloudy[i,k] = ref,b,cloudy
        y.ice[i,k],y.rain[i,k],y.keep[i,k] = ice,rain,keep
        y.liquid[i,k] = liquid
        y.pcape[i,k],y.thickness[i,k],y.weighted[i,k] = pcape,thickness,weighted
    end
    nothing
end

function draft_origin(i,_,m,x,y)
    @inbounds begin
        top,base = index(x.top[i,1]),index(x.base[i,1])
        start,minimum = 0,Inf
        rain = 0.0
        if top > 0
            for k in top+1:base-1
                h = x.static[i,k]+lv*x.water[i,k]
                if h < minimum
                    minimum,start = h,k
                end
                rain += x.rain[i,k]
            end
        end
        y.start[i] = rain > 0 ? Float64(start) : 0.0
    end
    nothing
end

@inline function liquid_qs(T,p)
    es = 611.2*exp(17.67*(T-273.15)/(T-29.65))
    0.622*es/(p-0.378*es)
end

@inline function draft_water(energy,phi,p,guess)
    t = guess
    @stencil for j in 1:4
        qs = liquid_qs(t,p)
        t -= (cp*t+lv*qs-(energy-phi))/(cp+lv^2*qs/((R/0.622)*t^2))
    end
    liquid_qs(t,p)
end

function descend(i,k,m,x,y)
    @inbounds begin
        top,base,start = index(x.top[i,1]),index(x.base[i,1]),index(x.start[i])
        K = length(m.ds)
        share = start>0 ? 0.3 : 0.0
        flying,produced,taken = 0.0,0.0,0.0
        if k > 1
            flying,produced,taken,share = y.flying[i,k-1],y.produced[i,k-1],y.taken[i,k-1],y.share[i,k-1]
        end
        T = x.θ[i,k]*Π(m,x.ps[i],k)
        made = x.ratio[i,k]*x.rain[i,k]
        melted = T>=273.15 ? flying : 0.0
        ice = x.ratio[i,k]*x.ice[i,k]-melted
        flying += ice
        produced += made-ice
        flux,water,energy,take,atbase = 0.0,0.0,0.0,0.0,1.0
        keep = 1.0
        if start > 0 && start <= k < K
            lower = x.phi[i,k+1]+x.upper[i,k+1]
            local_energy = x.static[i,k]+lv*x.water[i,k]
            if k == start
                keep = 0.0
                flux,energy,mixed = 1.0,local_energy,x.water[i,k]
            else
                energy = y.energy[i,k-1]
                mixed = y.water[i,k-1]
                atbase = y.atbase[i,k-1]
                if k <= base
                    keep = exp(-1e-4*(x.phi[i,k]+x.upper[i,k]-lower)/gravity)
                    flux = y.flux[i,k-1]/keep
                    energy = local_energy+(energy-local_energy)*keep
                    mixed = x.water[i,k]+(mixed-x.water[i,k])*keep
                    atbase = flux
                else
                    flux = atbase*(1-m.σ[k+1])/(1-m.σ[base+1])
                end
            end
            water = draft_water(energy,lower,x.ps[i]*m.σ[k+1],T)
            take = (water-mixed)*flux
            taken += take
            if taken > 0
                share = min(share,produced/taken)
            end
        end
        y.energy[i,k],y.water[i,k],y.flux[i,k],y.atbase[i,k] = energy,water,flux,atbase
        y.share[i,k],y.produced[i,k],y.taken[i,k] = max(0.0,share),produced,taken
        y.flying[i,k],y.frozen[i,k],y.take[i,k],y.keep[i,k] = flying,ice,take,keep
    end
    nothing
end

function deep_flux(i,k,m,x,y)
    @inbounds begin
        up,down,h,w = 0.0,0.0,0.0,0.0
        if k>1 && x.top[i,1]>0 && k>x.top[i,1]
            up = x.ratio[i,k]
            down = -x.share[i,length(m.ds)]*x.draft[i,k-1]
            h = up*(x.s[i,k]-x.static[i,k-1]) +
                down*(x.energy[i,k-1]-lv*x.draftq[i,k-1]-x.static[i,k])
            w = up*(x.w[i,k]-x.water[i,k-1]) + down*(x.draftq[i,k-1]-x.water[i,k])
        end
        y.up[i,k],y.down[i,k],y.h[i,k],y.w[i,k] = up,down,h,w
    end
    nothing
end

function plume_budget(i,k,m,x,y)
    @inbounds begin
        K = length(m.ds)
        layer = x.ps[i]*m.ds[k]
        per = gravity/layer
        net = x.up[i,k]*x.rain[i,k]-x.share[i,K]*x.take[i,k]
        dS = ((k==K ? 0.0 : x.h[i,k+1])-x.h[i,k]+lv*net+fusion*x.frozen[i,k])*per
        dQ = ((k==K ? 0.0 : x.w[i,k+1])-x.w[i,k]-net)*per
        wind = max(x.up[i,k],k==K ? 0.0 : x.up[i,k+1]) -
               min(x.down[i,k],k==K ? 0.0 : x.down[i,k+1])
        courant = wind*per*m.dt
        consumption = k==1 ? 0.0 : y.consumption[i,k-1]
        if x.top[i,1]>0 && x.top[i,1]<k<x.source[i,1]
            T = x.θ[i,k]*Π(m,x.ps[i],k)
            warming = dS/cp*(1+0.608*max(0.0,x.q[i,k])-max(0.0,x.qc[i,k]))+0.608*T*dQ
            consumption += warming*layer/x.virtual[i,k]
        end
        y.consumption[i,k] = consumption
        y.courant[i,k] = k == 1 ? courant : max(courant,y.courant[i,k-1])
        y.dS[i,k],y.dQ[i,k],y.net[i,k] = dS,dQ,net
    end
    nothing
end

function plume_strength(i,_,m,x,y)
    @inbounds begin
        K = length(m.ds)
        rate = 0.0
        if x.top[i,1]>0 && x.cloudy[i,1]>0 && x.consumption[i,K]>0 && x.weighted[i,1]>0
            turnover = x.thickness[i,1]^2/x.weighted[i,1]
            tau = clamp((1+1.66*sqrt(m.area[i])/125000)*turnover,720.0,10800.0)
            gate = clamp(0.5+(50-x.cin[i,1])/50,0.0,1.0)
            mass = x.ps[i]*(1-m.σ[index(x.source[i,1])])
            pcape = x.pcape[i,1]
            if haskey(x,:forcing) && x.mass[i,K] > 0
                base = index(x.base[i,1])
                wind = max(2.0,x.wind[i,K]/x.mass[i,K])
                height = (x.phi[i,base]+x.upper[i,base]-m.terrain[i])/gravity
                boundary_time = m.land[i]>0 ? turnover : height/wind
                pcape = max(0.05*pcape,pcape-boundary_time*max(0.0,x.forcing[i,K]))
            end
            rate = min(m.opening[i]*gate*pcape/(tau*x.consumption[i,K]),0.1*mass/(gravity*m.dt))
            if x.courant[i,K]*rate > 1
                rate = 1/x.courant[i,K]
            end
        end
        y.rate[i] = rate > 1e-6 ? rate : 0.0
    end
    nothing
end

function deep_adjust(i,r,m,x,y)
    @inbounds begin
        K = length(m.ds)
        k = K-r+1
        dt = m.dt*x.rate[i]
        T,q,qc = x.θ[i,k],x.q[i,k],x.qc[i,k]
        active = x.shallow[i,k]
        cover,path = x.cover[i,k],x.path[i,k]
        if dt > 0
            ex = Π(m,x.ps[i],k)
            cover,path = 0.0,0.0
            if k<K && x.liquid[i,k]>0 && k>=x.top[i,1]
                # The base interface starts at 1 m/s when mixing begins.
                # Its lower neighbor was stored before this trigger fired.
                lower = k+1 == x.base[i,1] ? 1.0 : x.w2[i,k+1]
                speed = sqrt(max(1.0,0.5*(x.w2[i,k]+lower)))
                mass = 0.5*(x.up[i,k]+x.up[i,k+1])*x.rate[i]
                cover = min(1.0,mass*R*x.initial[i,k]*ex/(x.ps[i]*mid(m,k)*speed))
                path = cover*x.liquid[i,k]
            end
            T = x.initial[i,k]+dt*x.dS[i,k]/(cp*ex)
            q = x.vapor[i,k]+dt*x.dQ[i,k]
            T,q,qc = adjust_phase(T,q,x.cloud[i,k],x.ps[i]*mid(m,k),ex,critical(mid(m,k)))
            active = k >= x.top[i,1] ? 1.0 : 0.0
        end
        y.θ[i,k],y.q[i,k],y.qc[i,k],y.active[i,k] = T,q,qc,active
        y.cover[i,k],y.path[i,k] = cover,path
        y.fall[i,k],y.frozen[i,k] = dt*x.net[i,k],dt*x.frozen[i,k]
        y.reserve[i,k] = k==K ? 0.0 : max(0.0,y.reserve[i,k+1]-y.fall[i,k+1])
        y.below[i,k] = dt>0 && k>x.base[i,1] ? 1.0 : 0.0
    end
    nothing
end

const gravity = 9.806
const lv = 2.5e6

@inline critical(mid) = 0.75 + 0.225 * exp(1 - inv(mid)^2)

function saturation_adjustment(i,k,m,x,y)
    @inbounds begin
        σ = mid(m,k)
        y.θ[i,k],y.q[i,k],y.qc[i,k] = adjust_phase(
            x.θ[i,k],x.q[i,k],x.qc[i,k],x.ps[i]*σ,Π(m,x.ps[i],k),critical(σ))
    end
    nothing
end

"""Top-down fluxes are layer-integrated kg/m². Stored interface fluxes
allow the transpose to visit each layer once from the ground upward."""
function precipitation(i,k,m,x,y)
    @inbounds begin
        σ = mid(m,k)
        p = σ*x.ps[i]
        ex = Π(m,x.ps[i],k)
        mass = x.ps[i]*m.ds[k]/gravity
        θ,q,qc = x.θ[i,k],x.q[i,k],x.qc[i,k]
        rain = k == 1 ? 0.0 : y.rain[i,k-1]
        ice_in = k == 1 ? 0.0 : y.ice[i,k-1]
        fog_in = k == 1 ? 0.0 : y.fog[i,k-1]
        if rain > 0 && qc <= 1e-7
            qs,slope = cloud_saturation(θ*ex,p)
            evaporation = min(rain,max(0.0,(qs-q)/(1+lv*slope/cp))*mass)
            rain -= evaporation
            q += evaporation/mass
            θ -= lv*evaporation/(mass*cp*ex)
        end
        stream,snow = 0.0,0.0
        if haskey(x,:fall)
            stream = max(0.0,(k==1 ? 0.0 : y.stream[i,k-1])+x.fall[i,k])
            arriving = (k==1 ? 0.0 : y.snow[i,k-1])+x.frozen[i,k]
            snow = clamp(arriving,0.0,stream)
            θ -= fusion*(arriving-snow)/(mass*cp*ex)
            spare = stream-x.reserve[i,k]
            if spare>0 && x.below[i,k]>0 && qc<=1e-7
                temp = θ*ex
                qs = liquid_qs(temp,p)
                slope = qs*lv/((R/0.622)*temp^2)
                airborne = -stream*expm1(-1e-3*max(0.0,1-q/qs)*R*temp*m.ds[k]/(σ*gravity))
                evaporated = min(spare,airborne,max(0.0,(qs-q)/(1+lv*slope/cp))*mass)
                sublimated = evaporated*snow/stream
                stream -= evaporated
                snow -= sublimated
                q += evaporated/mass
                θ -= (lv*evaporated+fusion*sublimated)/(mass*cp*ex)
            end
        end
        y.stream[i,k],y.snow[i,k] = stream,snow
        T = θ*ex
        if T >= 273.15
            rain += ice_in
        else
            qc += ice_in/mass
        end
        share = 1 - (1 - clamp((T-235.15)/(273.15-235.15),0.0,1.0))^2.2
        frozen = (1-share)*qc
        liquid = share*qc
        ice_out = 0.0
        if frozen > 0
            qs,slope = cloud_saturation(T,p)
            width = (1-critical(σ))*qs/(1+lv*slope/cp)
            cover = qc >= width ? 1.0 : max(1e-7,sqrt(qc/width))
            speed = 2.5*(p/(R*T)*frozen/cover)^0.16
            courant = speed*m.dt*σ*gravity/(R*T*m.ds[k])
            leaving = frozen*courant/(1+courant)
            qc -= leaving
            ice_out = leaving*mass
        end
        qc += fog_in/mass
        liquid += fog_in/mass
        fog_out = 0.0
        if k >= length(m.ds)-1
            if liquid > 0
                drops = m.land[i] == 1 ? 150.0 : 60.0
                speed = 7.32e5*(drops*1e6)^(-2/3)*(p/(R*T)*liquid)^(2/3)
                courant = speed*m.dt*σ*gravity/(R*T*m.ds[k])
                leaving = liquid*courant/(1+courant)
                qc -= leaving
                if k == length(m.ds)
                    rain += leaving*mass
                else
                    fog_out = leaving*mass
                end
                kept = liquid-leaving
                if kept > 0
                    drizzle = -kept*expm1(-1350*1.5*drops^(-1.79)*kept^1.47*m.dt)
                    qc -= drizzle
                    rain += mass*drizzle
                end
            end
        elseif liquid > 0
            rate = T < 268.16 ? 1 + 0.5*sqrt(min(268.16-T,268.16-250.16)) : 1.0
            excess = max(0.0,liquid-2e-4/rate)
            coupled = haskey(x,:phi) && m.regime[i] == 3 && x.phi[i,k]-m.terrain[i] < gravity*m.top[i]
            share = haskey(x,:active) && x.active[i,k]>0 ? 0.0 : coupled ? 1.0 : m.ice[i]
            lifetime = 3600+7200*share
            converted = min(liquid,excess*(1-exp(-1e-3*rate*m.dt))+liquid*(1-exp(-rate*m.dt/lifetime)))
            qc -= converted
            rain += mass*converted
        end
        y.θ[i,k],y.q[i,k],y.qc[i,k] = θ,q,qc
        y.ice[i,k],y.rain[i,k],y.fog[i,k] = ice_out,rain,fog_out
        y.moved[i,k] = ice_out > 0 || fog_out > 0 || (k > 1 && y.moved[i,k-1] > 0) ? 1.0 : 0.0
    end
    nothing
end

function surface_precipitation(i,_,k,x,y)
    @inbounds y.rain[i] = x.rain[i,k]+x.ice[i,k]+x.stream[i,k]
    nothing
end

function balance_column(i,k,m,x,y)
    @inbounds begin
        θ,q,qc = x.θ[i,k],x.q[i,k],x.qc[i,k]
        if x.moved[i,length(m.ds)] > 0
            σ = mid(m,k)
            θ,q,qc = adjust_phase(θ,q,qc,x.ps[i]*σ,Π(m,x.ps[i],k),critical(σ))
        end
        if k > 1
            q += y.deficit[i,k-1]/m.ds[k]
            qc += y.deficit_cloud[i,k-1]/m.ds[k]
        end
        y.θ[i,k],y.q[i,k],y.qc[i,k] = θ,max(0.0,q),max(0.0,qc)
        y.deficit[i,k] = min(q,0.0)*m.ds[k]
        y.deficit_cloud[i,k] = min(qc,0.0)*m.ds[k]
    end
    nothing
end

function microphysics!(p,m,g,s,dt,convection,finish,b,buoyancy,history)
    c,k = length(m.area),length(m.ds)
    sz = (c,k)
    ps,u = s.ps,s.u
    fields = (;θ=sz,q=sz,qc=sz)
    moist = op!(p,saturation_adjustment,m,(;ps,θ=s.θ,q=s.q,qc=s.qc),fields,c,k)
    saturated = moist
    if convection !== false
        moist,u = mix_clouds!(p,m,g,b,s,moist,dt,buoyancy,convection===:deep,history)
    end
    boundary = convection === false ? (;) : (;regime=b.regime,top=b.top,terrain=m.terrain)
    flux = op!(p,precipitation,(;ds=m.ds,σ=m.σ,dt,land=g.land,ice=g.ice,boundary...),(;ps,moist...),
               (;fields...,rain=sz,ice=sz,fog=sz,moved=sz,stream=sz,snow=sz),c,k;column=true)
    rain = op!(p,surface_precipitation,k,(;rain=flux.rain,ice=flux.ice,stream=flux.stream),(;rain=(c,)),c).rain
    out = finish ? op!(p,balance_column,m,(;ps,θ=flux.θ,q=flux.q,qc=flux.qc,moved=flux.moved),
        (;fields...,deficit=sz,deficit_cloud=sz),c,k;column=true) : flux
    stages = (;saturation=(;ps,saturated...),convection=(;ps,moist...),precipitation=(;ps,flux...),balance=(;ps,out...))
    (;ps,θ=out.θ,u,q=out.q,qc=out.qc),rain,moist,stages
end

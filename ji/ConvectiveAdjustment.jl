"""Merge statically unstable blocks bottom-up. The common surface-pressure
factor in Exner cancels from each normalized heat weight."""
function dry_mix(i,_,m,x,y)
    @inbounds begin
        n = 0
        K = length(m.ds)
        for k in K:-1:1
            n += 1
            y.top[i,n] = k
            y.heat[i,n] = x.θ[i,k]*m.w[k]
            y.weight[i,n] = m.w[k]
            while n > 1 && y.heat[i,n-1]/y.weight[i,n-1] > (1+1e-6)*y.heat[i,n]/y.weight[i,n]
                y.top[i,n-1] = k
                y.heat[i,n-1] += y.heat[i,n]
                y.weight[i,n-1] += y.weight[i,n]
                n -= 1
            end
        end
        bottom = K
        for b in 1:n
            top = Int(y.top[i,b])
            mass,vapor,cloud = 0.0,0.0,0.0
            for k in top:bottom
                mass += m.ds[k]
                vapor += x.q[i,k]*m.ds[k]
                cloud += x.qc[i,k]*m.ds[k]
            end
            for k in top:bottom
                y.θ[i,k] = y.heat[i,b]/y.weight[i,b]
                y.q[i,k] = vapor/mass
                y.qc[i,k] = cloud/mass
                y.base[i,k] = top
            end
            bottom = top-1
        end
    end
    nothing
end

function dry_transpose(i,_,m,x,y)
    @inbounds begin
        bottom = length(m.ds)
        while bottom > 0
            top = Int(m.base[i,bottom])
            heat,mass,t,q,qc = 0.0,0.0,0.0,0.0,0.0
            for k in top:bottom
                heat += m.w[k]
                mass += m.ds[k]
                t += x.θ[i,k]
                q += x.q[i,k]
                qc += x.qc[i,k]
            end
            for k in top:bottom
                y.θ[i,k] += t*m.w[k]/heat
                y.q[i,k] += q*m.ds[k]/mass
                y.qc[i,k] += qc*m.ds[k]/mass
            end
            bottom = top-1
        end
    end
    nothing
end

function convective_adjustment!(p,m,s)
    c,K = size(s.q.value)
    shape = (c,K)
    geom = (;ds=m.ds,w=diff(m.σ.^(1+κ)))
    fields = (;θ=s.θ,q=s.q,qc=s.qc)
    output = op!(p,dry_mix,geom,fields,
        (;θ=shape,q=shape,qc=shape,top=shape,heat=shape,weight=shape,base=shape),c)
    geom_rev = (;geom...,base=output.base.value)
    dx,dy = gradients(fields),gradients(output)
    p.reverse[end] = if p.gpu
        () -> (@cuda threads=128 blocks=cld(c,128) device_forward(dry_transpose,geom_rev,dy,dx,c))
    else
        () -> cpu_loop(dry_transpose,geom_rev,dy,dx,c,1)
    end
    (;ps=s.ps,θ=output.θ,u=s.u,q=output.q,qc=output.qc)
end

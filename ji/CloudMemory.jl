"""WebGCM's carried cumulus fraction and grid-mean condensate, and
the previous 12 levels of subcloud virtual temperature."""
function read_memory(path,s)
    c,k = size(s.θ)
    open(path) do io
        function read_layers()
            count = Int(read(io,Int32))
            0 <= count <= k || error("Invalid memory depth")
            a = zeros(c,k)
            a[:,k-count+1:k] = read!(io,Matrix{Float64}(undef,c,count))
            a
        end
        cover,water,previous = read_layers(),read_layers(),read_layers()
        eof(io) || error("Incorrect memory file size")
        (;s...,cover,cumulus=cover.*water,previous)
    end
end

function remember(i,k,m,x,y)
    @inbounds begin
        cover,path = 0.0,0.0
        if mid(m,k)*110000 > 70000
            cover = x.cover[i,k]+(x.old[i,k]-x.cover[i,k])*m.keep
            path = x.path[i,k]+(x.cumulus[i,k]-x.path[i,k])*m.keep
            if cover < 1e-6
                cover,path = 0.0,0.0
            end
        end
        y.cover[i,k],y.cumulus[i,k] = cover,path
        y.previous[i,k] = k > length(m.ds)-12 ?
            x.θ[i,k]*Π(m,x.ps[i],k)*(1+0.608*max(0.0,x.q[i,k])-max(0.0,x.qc[i,k])) : 0.0
    end
    nothing
end

function memory_fields!(p,m,state,history,moist,dt)
    c,k = size(state.q.value)
    shape = (c,k)
    op!(p,remember,(;σ=m.σ,ds=m.ds,keep=exp(-dt/1800)),
        (;ps=state.ps,θ=state.θ,q=state.q,qc=state.qc,cover=moist.cover,path=moist.path,
          old=history.cover,cumulus=history.cumulus),
        (;cover=shape,cumulus=shape,previous=shape),c,k)
end

@inline function cell_speed(i,k,m,u)
    a,b,c = 0.0,0.0,0.0
    @inbounds @stencil for l in 1:6
        if l <= m.degree[i]
            e = m.edges[l,i]
            w = 0.5*m.dc[e]*m.dv[e]*u[e,k]/m.area[i]
            a += w*m.normal[1,e]
            b += w*m.normal[2,e]
            c += w*m.normal[3,e]
        end
    end
    sqrt(max(1e-30,a*a+b*b+c*c))
end

function boundary_forcing(i,k,m,x,y)
    @inbounds begin
        forcing,wind,mass = 0.0,0.0,0.0
        if k > length(m.ds)-12 && k >= x.base[i,1]
            layer = x.ps[i]*m.ds[k]
            if x.previous[i,k] > 0
                forcing = layer*(x.virtual[i,k]-x.previous[i,k])/m.dt
            end
            wind = layer*cell_speed(i,k,m,x.u)
            mass = layer
        end
        y.forcing[i,k] = forcing+(k==1 ? 0.0 : y.forcing[i,k-1])
        y.wind[i,k] = wind+(k==1 ? 0.0 : y.wind[i,k-1])
        y.mass[i,k] = mass+(k==1 ? 0.0 : y.mass[i,k-1])
    end
    nothing
end

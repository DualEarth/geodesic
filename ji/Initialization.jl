module Initialization
using ..CloudForecast
using ..CloudForecast: R,g

"""Geographic data for a global geodesic C-grid. Latitudes and longitudes are radians."""
struct Geometry
    σ::Vector{Float64}
    lat::Vector{Float64}
    lon::Vector{Float64}
    land::Vector{UInt8}
    Φ::Vector{Float64}
    cells::Matrix{Int32}
    edge_lat::Vector{Float64}
    position::Matrix{Float64}
    normal::Matrix{Float64}
end

function geometry(path)
    open(path) do io
        version,c,e,k = read!(io,Vector{Int32}(undef,4))
        version == 1 && e == 3*c-6 && 1 <= k <=128 || error("Bad mesh file")
        field(T,dims...) = read!(io,Array{T}(undef,dims...))
        grid = Geometry(field(Float64,k+1),field(Float64,c),field(Float64,c),
            field(UInt8,c),field(Float64,c),field(Int32,2,e).+Int32(1),
            field(Float64,e),field(Float64,3,e),field(Float64,3,e))
        eof(io) || error("Unexpected mesh length")
        grid
    end
end

function stencil(lat,lon)
    x = mod(rad2deg(lon),360)
    y = clamp(90-rad2deg(lat),0,180)
    i,j = floor(Int,x),min(floor(Int,y),179)
    (i+1,mod(i+1,360)+1,j+1,x-i,y-j)
end
@inline function sample(A, loc, k=1)
    i,l,j,a,b=loc
    (1-b)*((1-a)*A[i,j,k]+a*A[l,j,k])+b*((1-a)*A[i,j+1,k]+a*A[l,j+1,k])
end
@inline function bracket(logp,p)
    x=log(p)
    j=clamp(searchsortedfirst(logp,x),2,length(logp))
    (j,clamp((x-logp[j-1])/(logp[j]-logp[j-1]),0,1))
end
@inline function sample_level(A,loc,z)
    j,w=z
    (1-w)*sample(A,loc,j-1)+w*sample(A,loc,j)
end

function fields(path,n)
    open(path) do io
        plane()=read!(io,Matrix{Float32}(undef,360,181))
        volume()=read!(io,Array{Float32}(undef,360,181,n))
        a=(msl=plane(),skin=plane(),air=plane(),ice=plane(),T=volume(),q=volume(),
           u=volume(),v=volume(),qc=volume(),cloud=plane())
        eof(io) || error("Unexpected data beyond input fields")
        a
    end
end

"""Interpolate in longitude, latitude and log pressure, then project winds onto edge normals."""
function remap(grid,levels,a)
    issorted(levels) && all(>(0),diff(levels)) || error("Missing pressure levels")
    logp=log.(100 .* levels)
    c,e,k=length(grid.lat),length(grid.edge_lat),length(grid.σ)-1
    ps,ts,ice,cover = ntuple(_ -> zeros(c),4)
    θ,q,qc = ntuple(_ -> zeros(c,k),3)
    u = zeros(e,k)
    σ = grid.σ
    mid = (σ[1:end-1]+σ[2:end])/2
    for i in 1:c
        loc=stencil(grid.lat[i],grid.lon[i])
        Φ=grid.Φ[i]
        ps[i]=sample(a.msl,loc)*exp(-Φ/(R*(sample(a.air,loc)+0.00325*Φ/g)))
        28000 < ps[i] < 113000 || error("Surface pressure out of range")
        land=grid.land[i] != 0
        ci=land ? 0.0 : clamp(sample(a.ice,loc),0,1)
        cover[i]=ci < 0.01 ? 0.0 : ci
        ice[i]=cover[i]*(grid.lat[i]>0 ? 1.5 : 0.7)
        skin=sample(a.skin,loc)
        ts[i]=land ? skin : ice[i]>0 ? 271.35 : clamp(skin,271.35,310)
        for l in 1:k
            p=ps[i]*mid[l]
            z=bracket(logp,p)
            T=sample_level(a.T,loc,z)
            θ[i,l]=T/exner(ps[i],σ[l],σ[l+1])
            q[i,l]=clamp(sample_level(a.q,loc,z),0,saturation(T,p))
            qc[i,l]=max(0,sample_level(a.qc,loc,z))
        end
    end
    for j in 1:e
        lat=grid.edge_lat[j]
        lon=atan(grid.position[2,j],grid.position[1,j])
        loc=stencil(lat,lon)
        x,y,z=grid.normal[1,j],grid.normal[2,j],grid.normal[3,j]
        east=y*cos(lon)-x*sin(lon)
        north=z*cos(lat)-sin(lat)*(x*cos(lon)+y*sin(lon))
        pressure=0.5*(ps[grid.cells[1,j]]+ps[grid.cells[2,j]])
        for l in 1:k
            b=bracket(logp,pressure*mid[l])
            u[j,l]=east*sample_level(a.u,loc,b)+north*sample_level(a.v,loc,b)
        end
    end
    (ps,θ,u,ts,q,qc,ice,cover)
end

function prepare(dir)
    grid=geometry(joinpath(dir,"geometry.dat"))
    for line in eachline(joinpath(dir,"remap.tsv"))
        src,levels,dest=split(line,'\t')
        p=parse.(Float64,split(levels,','))
        a=fields(src,length(p))
        output=remap(grid,p,a)
        open(dest,"w") do io
            for field in output
                all(isfinite,field) || error("Nonfinite analysis")
                write(io,Float32.(field))
            end
        end
    end
end
end

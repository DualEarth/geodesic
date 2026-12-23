include("sigma_parity.jl")
include("../ji/Atmosphere.jl")
using .Atmosphere, CUDA
CUDA.allowscalar(false)

function compare_rk(m,s)
    model = build(m,300.0)
    load_state!(model,s)
    for (key,field) in pairs(forward!(model))
        err = maximum(abs.(Array(field) .- advanced[key]))
        @show key err
        @test isapprox(Array(field),advanced[key],rtol=1e-9)
    end
    seed = state_like(s)
    seed.qc .= reshape(sin.(1:length(s.qc)),size(s.qc))
    seed.q .= reshape(cos.(1:length(s.q)),size(s.q))
    bar = map(Array,backward!(model,seed))
    @show map(maximum,bar)
    function objective(x)
        rk4!(result,scratch,m,x,300.)
        sum(result.qc .* seed.qc)+sum(result.q .* seed.q)
    end
    for key in keys(s)
        v = reshape(sin.((1:length(s[key])).*0.003),size(s[key]))
        h = (ps=0.1,θ=1e-3,u=1e-3,q=1e-7,qc=1e-7)[key]
        a,b = deepcopy(s),deepcopy(s)
        a[key] .+= h .* v
        b[key] .-= h .* v
        fd = (objective(a)-objective(b))/(2*h)
        ad = sum(bar[key].*v)
        @show key fd ad
        @test isapprox(fd,ad,rtol=1e-4,atol=1e-10)
    end
end
@testset "CUDA atmospheric RK4" compare_rk(m,s)

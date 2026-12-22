using Test
include("../ji/SigmaDynamics.jl")
using .SigmaDynamics

m,s,reference,advanced = SigmaDynamics.read_sigma(only(ARGS);reference=true)
scratch=rk_workspace(m,s)
result=state_like(s)
@testset "Centered dynamics and RK4 vs JS" begin
    tendency!(result,scratch.work,m,s)
    for key in keys(s)
        println(key," tendency max error ", maximum(abs.(result[key]-reference[key])))
        @test isapprox(result[key], reference[key],rtol=1e-9)
    end
    @test abs(sum(m.area .* result.ps)) < sum(abs.(m.area .* result.ps))*1e-10
    rk4!(result,scratch,m,s,300.)
    for key in keys(s)
        println(key," step max error ", maximum(abs.(result[key]-advanced[key])))
        @test isapprox(result[key],advanced[key],rtol=1e-10)
    end
end
timing = @elapsed for _ in 1:4
    rk4!(result,scratch,m,s,300.)
end
println("Julia dynamics, ms/step ", 250*timing)

using Test
include("../scripts/forecast/atmospheric.jl")

# Compare the segmented adjoint with the sum of independent, full-history
# pullbacks. This checks *every* state field and the contribution of the
# earlier observation, without relying on a finite difference at a switch.
function test_multi_window(dir,method)
    grid,state,masks = window_inputs(dir)
    @test size(masks,2) == 2
    model,s,n = cuda_model(dir,grid,state)
    track = checkpoints(model,s,2n)
    first_image = GPUWindow.observation(grid,track[n+1],masks[:,1];method)
    second_image = GPUWindow.observation(grid,last(track),masks[:,2];method)
    one = pullback!(model,view(track,1:n+1),first_image.seed)
    two = pullback!(model,track,second_image.seed)
    @test maximum(abs,one.q) > 0 && maximum(abs,two.q) > 0
    # The one-frame specialization must match the original 3 h method.
    baseline,single = GPUWindow.trajectory!(model,grid,s,masks[:,1:1],n;gradient=true,method)
    @test baseline.cost ≈ first_image.cost
    combined,bar = GPUWindow.trajectory!(model,grid,s,masks,n;gradient=true,method)
    @test combined.cost ≈ (first_image.cost+second_image.cost)/2
    @test combined.mae ≈ (first_image.mae+second_image.mae)/2
    @test combined.errors ≈ [first_image.mae,second_image.mae]
    for k in keys(bar)
        @test isapprox(single[k],one[k];rtol=1e-8,atol=1e-12)
        @test isapprox(bar[k],(one[k].+two[k])./2;rtol=1e-8,atol=1e-12)
    end
    invalid = copy(masks)
    invalid[:,1] .= -1
    @test_throws ErrorException GPUWindow.trajectory!(model,grid,s,invalid,n)
    @test_throws ArgumentError GPUWindow.trajectory!(model,grid,s,masks[:,1:0],n)
    # Perturb a single moist layer to avoid switching many plume decisions.
    v = Array(bar.q)
    ix = argmax(abs.(s.q .* v))
    function objective(delta)
        a = deepcopy(s)
        a.q[ix] += delta
        GPUWindow.trajectory!(model,grid,a,masks,n;method).cost
    end
    h = min(1e-10,s.q[ix]*1e-6)
    fd = (objective(h)-objective(-h))/(2h)
    println("6 h vapor derivative ",ix," finite ",fd," adjoint ",v[ix])
    @test isapprox(fd,v[ix];rtol=5e-3,atol=1e-6)
end

args = filter(a -> !startswith(a,"--"),ARGS)
method = length(args)==1 ? :opacity : Symbol(args[2])
@testset "Multi-observation CUDA adjoint" test_multi_window(first(args),method)

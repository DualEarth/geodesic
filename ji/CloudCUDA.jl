module CloudCUDA
using CUDA
using ..CloudForecast

function transport!(out, x, neighbor, rate, dt)
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    b = blockIdx().y
    if i <= size(x,1)
        @inbounds out[i,b] = advance_cell(x,neighbor,rate,dt,i,b)
    end
    return
end

function step_gpu!(out,x,neighbor,rate,dt)
    @cuda threads=128 blocks=(cld(size(x,1),128),size(x,2)) transport!(out,x,neighbor,rate,dt)
end

function forecast_gpu(analysis,hours)
    CUDA.functional() || error("CUDA device unavailable")
    forecast(analysis,hours; transfer=CuArray, advance! = step_gpu!)
end
end

#include <cuda_runtime.h>
#include <cmath>

__global__ void selu_kernel(float* output, const float* input) {
    int tid = blockIdx.x * 64 + threadIdx.x;
    int stride = 64 * 128 * 78; // 128 blocks per SM for better occupancy
    
    const float alpha = 1.673263242354377f;
    const float scale = 1.0507009873554804587945619834934f;
    const float scale_alpha = scale * alpha;
    const float alpha_val = alpha;
    
    const float4* input4 = reinterpret_cast<const float4*>(input);
    float4* output4 = reinterpret_cast<float4*>(output);
    const int64_t elements4 = 4096LL * 393216LL / 4LL;
    
    for (int64_t i = tid; i < elements4; i += stride) {
        float4 x = input4[i];
        
        float y0 = x.x > 0.0f ? scale * x.x : scale_alpha * (exp(x.x) - 1.0f);
        float y1 = x.y > 0.0f ? scale * x.y : scale_alpha * (exp(x.y) - 1.0f);
        float y2 = x.z > 0.0f ? scale * x.z : scale_alpha * (exp(x.z) - 1.0f);
        float y3 = x.w > 0.0f ? scale * x.w : scale_alpha * (exp(x.w) - 1.0f);
        
        output4[i] = make_float4(y0, y1, y2, y3);
    }
}

extern "C" void selu_launcher(float* output, const float* input, cudaStream_t stream) {
    int blocks = 128 * 78;
    selu_kernel<<<blocks, 64, 0, stream>>>(output, input);
}
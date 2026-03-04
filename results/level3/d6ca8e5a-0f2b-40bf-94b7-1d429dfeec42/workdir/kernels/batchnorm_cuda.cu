
#include <cuda_runtime.h>

__global__ void batchnorm_forward_vectorized_kernel(const float* x, const float* weight, const float* bias,
                                                    const float* running_mean, const float* running_var,
                                                    float eps, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * 64 + threadIdx.x;  // 64 threads per block
    int vec_size = 4;  // Process 4 floats at once
    
    if (idx < N * C * H * W / vec_size) {
        int base_idx = idx * vec_size;
        int n = base_idx / (C * H * W);
        int rem = base_idx % (C * H * W);
        int c = rem / (H * W);
        
        float gamma = weight[c];
        float beta = bias[c];
        float mean = running_mean[c];
        float var = running_var[c];
        float inv_std = rsqrt(var + eps);
        float scale = gamma * inv_std;
        float shift = beta - mean * scale;
        
        // Load 4 consecutive floats
        float4 val = reinterpret_cast<const float4*>(x)[idx];
        
        // Normalize and apply affine
        float4 out_val;
        out_val.x = val.x * scale + shift;
        out_val.y = val.y * scale + shift;
        out_val.z = val.z * scale + shift;
        out_val.w = val.w * scale + shift;
        
        // Store 4 consecutive floats
        reinterpret_cast<float4*>(output)[idx] = out_val;
    }
}

__global__ void batchnorm_relu_vectorized_kernel(const float* x, const float* weight, const float* bias,
                                                 const float* running_mean, const float* running_var,
                                                 float eps, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * 64 + threadIdx.x;  // 64 threads per block
    int vec_size = 4;  // Process 4 floats at once
    
    if (idx < N * C * H * W / vec_size) {
        int base_idx = idx * vec_size;
        int n = base_idx / (C * H * W);
        int rem = base_idx % (C * H * W);
        int c = rem / (H * W);
        
        float gamma = weight[c];
        float beta = bias[c];
        float mean = running_mean[c];
        float var = running_var[c];
        float inv_std = rsqrt(var + eps);
        float scale = gamma * inv_std;
        float shift = beta - mean * scale;
        
        // Load 4 consecutive floats
        float4 val = reinterpret_cast<const float4*>(x)[idx];
        
        // Normalize, apply affine, and relu
        float4 out_val;
        out_val.x = max(val.x * scale + shift, 0.0f);
        out_val.y = max(val.y * scale + shift, 0.0f);
        out_val.z = max(val.z * scale + shift, 0.0f);
        out_val.w = max(val.w * scale + shift, 0.0f);
        
        // Store 4 consecutive floats
        reinterpret_cast<float4*>(output)[idx] = out_val;
    }
}

__global__ void batchnorm_relu6_vectorized_kernel(const float* x, const float* weight, const float* bias,
                                                  const float* running_mean, const float* running_var,
                                                  float eps, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * 64 + threadIdx.x;  // 64 threads per block
    int vec_size = 4;  // Process 4 floats at once
    
    if (idx < N * C * H * W / vec_size) {
        int base_idx = idx * vec_size;
        int n = base_idx / (C * H * W);
        int rem = base_idx % (C * H * W);
        int c = rem / (H * W);
        
        float gamma = weight[c];
        float beta = bias[c];
        float mean = running_mean[c];
        float var = running_var[c];
        float inv_std = rsqrt(var + eps);
        float scale = gamma * inv_std;
        float shift = beta - mean * scale;
        
        // Load 4 consecutive floats
        float4 val = reinterpret_cast<const float4*>(x)[idx];
        
        // Normalize, apply affine, and relu6
        float4 out_val;
        out_val.x = min(max(val.x * scale + shift, 0.0f), 6.0f);
        out_val.y = min(max(val.y * scale + shift, 0.0f), 6.0f);
        out_val.z = min(max(val.z * scale + shift, 0.0f), 6.0f);
        out_val.w = min(max(val.w * scale + shift, 0.0f), 6.0f);
        
        // Store 4 consecutive floats
        reinterpret_cast<float4*>(output)[idx] = out_val;
    }
}

extern "C" void batchnorm_forward_launcher(const float* x, const float* weight, const float* bias,
                                          const float* running_mean, const float* running_var,
                                          float eps, float* output, int N, int C, int H, int W) {
    int blocks = (N * C * H * W + 4 * 64 - 1) / (4 * 64);
    batchnorm_forward_vectorized_kernel<<<blocks, 64>>>(x, weight, bias, running_mean, running_var, eps, output, N, C, H, W);
}

extern "C" void batchnorm_relu_forward_launcher(const float* x, const float* weight, const float* bias,
                                                const float* running_mean, const float* running_var,
                                                float eps, float* output, int N, int C, int H, int W) {
    int blocks = (N * C * H * W + 4 * 64 - 1) / (4 * 64);
    batchnorm_relu_vectorized_kernel<<<blocks, 64>>>(x, weight, bias, running_mean, running_var, eps, output, N, C, H, W);
}

extern "C" void batchnorm_relu6_forward_launcher(const float* x, const float* weight, const float* bias,
                                                 const float* running_mean, const float* running_var,
                                                 float eps, float* output, int N, int C, int H, int W) {
    int blocks = (N * C * H * W + 4 * 64 - 1) / (4 * 64);
    batchnorm_relu6_vectorized_kernel<<<blocks, 64>>>(x, weight, bias, running_mean, running_var, eps, output, N, C, H, W);
}

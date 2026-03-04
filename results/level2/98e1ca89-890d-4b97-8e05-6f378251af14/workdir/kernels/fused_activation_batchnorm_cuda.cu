#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float softplus_func(float x) {
    return log1pf(exp(x));
}

__global__ void fused_activation_batchnorm_kernel_optimized(const float* input, const float* conv_bias,
                                                          const float* bn_weight, const float* bn_bias,
                                                          const float* running_mean, const float* running_var,
                                                          float* output, float eps,
                                                          int batch_size, int channels, int height, int width) {
    int tid = blockIdx.x * 128 + threadIdx.x;
    int total_elements = batch_size * channels * height * width;

    float4* out4 = reinterpret_cast<float4*>(output);
    int out4_size = total_elements / 4;

    while (tid < out4_size) {
        // Read 4 floats at once
        float4 x4 = *reinterpret_cast<const float4*>(input + tid * 4);
        
        // Calculate channel index for this thread block
        int base_idx = tid * 4;
        int channel = ((base_idx) / (height * width)) % channels;
        
        // Load all necessary constants
        float c_bias = conv_bias[channel];
        float gamma = bn_weight[channel];
        float beta = bn_bias[channel];
        float mean = running_mean[channel];
        float var = running_var[channel];
        float inv_std = rsqrt(var + eps);
        
        // Precompute constants for batch norm
        float gamma_inv_std = gamma * inv_std;
        float beta_adjust = beta - gamma_inv_std * mean;
        
        // Process each of the 4 elements
        float vals[4] = {x4.x, x4.y, x4.z, x4.w};
        float acts[4];
        
        for (int i = 0; i < 4; i++) {
            float x_val = vals[i] + c_bias;
            float sp = softplus_func(x_val);
            float tanh_sp = tanh(sp);
            acts[i] = x_val * tanh_sp;
        }
        
        // Compute batch norm for each element
        float out_vals[4];
        for (int i = 0; i < 4; i++) {
            out_vals[i] = gamma_inv_std * acts[i] + beta_adjust;
        }
        
        // Write 4 floats at once
        out4[tid] = make_float4(out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
        
        tid += 128 * gridDim.x;
    }
    
    // Handle remaining elements if total_elements not divisible by 4
    int rem = total_elements % 4;
    if (rem != 0 && tid == out4_size) {
        for (int i = 0; i < rem; i++) {
            int idx = total_elements - rem + i;
            float x_val = input[idx];
            
            int channel = ((idx) / (height * width)) % channels;
            
            float c_bias = conv_bias[channel];
            float gamma = bn_weight[channel];
            float beta = bn_bias[channel];
            float mean = running_mean[channel];
            float var = running_var[channel];
            float inv_std = rsqrt(var + eps);
            
            float x_val_bias = x_val + c_bias;
            float sp = softplus_func(x_val_bias);
            float tanh_sp = tanh(sp);
            float act_val = x_val_bias * tanh_sp;
            
            float normalized = gamma * (act_val - mean) * inv_std + beta;
            output[idx] = normalized;
        }
    }
}

extern "C" void fused_activation_batchnorm_launcher(const float* input, const float* conv_bias,
                                                   const float* bn_weight, const float* bn_bias,
                                                   const float* running_mean, const float* running_var,
                                                   float* output, float eps,
                                                   int batch_size, int channels, int height, int width,
                                                   cudaStream_t stream) {
    int total_elements = batch_size * channels * height * width;
    int out4_size = total_elements / 4;
    int blocks = (out4_size + 128 - 1) / 128;
    fused_activation_batchnorm_kernel_optimized<<<blocks, 128, 0, stream>>>(input, conv_bias, bn_weight, bn_bias,
                                                                             running_mean, running_var, output, eps,
                                                                             batch_size, channels, height, width);
}

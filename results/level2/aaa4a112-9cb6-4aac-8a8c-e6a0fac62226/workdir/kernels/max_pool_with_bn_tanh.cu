#include <cuda_runtime.h>

__global__ void max_pool_with_bn_tanh_kernel(
    float* output,
    const float* conv_out,
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    float eps) {
    
    const int idx = blockIdx.x * 128 + threadIdx.x;
    const int batch_size = 512;
    const int out_channels = 128;
    const int conv_out_h = 34;
    const int conv_out_w = 34;
    const int gn_h = 17;
    const int gn_w = 17;

    if (idx < batch_size * out_channels * gn_h * gn_w) {
        const int batch = idx / (out_channels * gn_h * gn_w);
        const int channel = (idx % (out_channels * gn_h * gn_w)) / (gn_h * gn_w);
        const int row = (idx % (gn_h * gn_w)) / gn_w;
        const int col = idx % gn_w;

        float max_val = -INFINITY;
        // Max pool over 2x2 kernel
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                const int conv_idx = batch * out_channels * conv_out_h * conv_out_w +
                                    channel * conv_out_h * conv_out_w +
                                    (row * 2 + i) * conv_out_w + (col * 2 + j);
                
                float val = conv_out[conv_idx];
                
                // Batch normalization
                float mean = bn_running_mean[channel];
                float var = bn_running_var[channel];
                float gamma = bn_weight[channel];
                float beta = bn_bias[channel];
                val = gamma * (val - mean) / sqrt(var + eps) + beta;
                
                // Tanh activation
                val = tanh(val);
                
                max_val = max(max_val, val);
            }
        }
        
        output[idx] = max_val;
    }
}

extern "C" void max_pool_with_bn_tanh_launcher(
    float* output,
    const float* conv_out,
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    float eps,
    cudaStream_t stream) {
    
    const int total_elements = 512 * 128 * 17 * 17;
    const int blocks = (total_elements + 128 - 1) / 128;

    max_pool_with_bn_tanh_kernel<<<blocks, 128, 0, stream>>>(
        output, conv_out, bn_weight, bn_bias, bn_running_mean, bn_running_var, eps
    );
}

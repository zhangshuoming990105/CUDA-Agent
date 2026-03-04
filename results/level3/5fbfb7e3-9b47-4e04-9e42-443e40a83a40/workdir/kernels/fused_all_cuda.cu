
#include <cuda_runtime.h>

__global__ void fused_all_kernel(const float* input, 
                                 const float* bn_weight, const float* bn_bias, 
                                 const float* running_mean, const float* running_var,
                                 const float* conv_weight, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int output_size = 128 * 64 * 128 * 128;

    const float eps = 1e-05f;

    if (idx < output_size) {
        int batch = idx / (64 * 128 * 128);
        int out_channel = (idx % (64 * 128 * 128)) / (128 * 128);
        int oh = (idx % (128 * 128)) / 128;
        int ow = idx % 128;
        
        int ih0 = oh * 2;
        int ih1 = ih0 + 1;
        int iw0 = ow * 2;
        int iw1 = iw0 + 1;

        float sum = 0.0f;
        
        // For each input channel
        for (int in_channel = 0; in_channel < 32; in_channel++) {
            float gamma = bn_weight[in_channel];
            float beta = bn_bias[in_channel];
            float mean = running_mean[in_channel];
            float var = running_var[in_channel];
            float inv_std = rsqrt(var + eps);
            
            float w = conv_weight[(out_channel * 32 + in_channel) * 1 * 1];
            
            // Sum over 4 input pixels
            float total_val = 0.0f;
            
            float val = input[(batch * 32 + in_channel) * 256 * 256 + ih0 * 256 + iw0];
            total_val += max((val - mean) * inv_std * gamma + beta, 0.0f);
            
            val = input[(batch * 32 + in_channel) * 256 * 256 + ih0 * 256 + iw1];
            total_val += max((val - mean) * inv_std * gamma + beta, 0.0f);
            
            val = input[(batch * 32 + in_channel) * 256 * 256 + ih1 * 256 + iw0];
            total_val += max((val - mean) * inv_std * gamma + beta, 0.0f);
            
            val = input[(batch * 32 + in_channel) * 256 * 256 + ih1 * 256 + iw1];
            total_val += max((val - mean) * inv_std * gamma + beta, 0.0f);
            
            sum += total_val * w;
        }

        output[idx] = sum / 4.0f;
    }
}

extern "C" void fused_all_launcher(const float* input, 
                                  const float* bn_weight, const float* bn_bias, 
                                  const float* running_mean, const float* running_var,
                                  const float* conv_weight, float* output, cudaStream_t stream) {
    int block_size = 256;
    int output_size = 128 * 64 * 128 * 128;
    int num_blocks = (output_size + block_size - 1) / block_size;

    fused_all_kernel<<<num_blocks, block_size, 0, stream>>>(input, bn_weight, bn_bias, running_mean, running_var, conv_weight, output);
}

#include <cuda_runtime.h>

__global__ void fused_post_process_kernel(
    float* output,
    const float* conv_out,
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    const float* gn_weight,
    const float* gn_bias,
    float eps) {
    
    const int idx = blockIdx.x * 128 + threadIdx.x;
    const int batch_size = 512;
    const int out_channels = 128;
    const int conv_out_h = 34;  // From (32-1)*1 + 5 - 2*1 + 1 = 34
    const int conv_out_w = 34;
    const int gn_h = 17;        // After max pool 34/2 = 17
    const int gn_w = 17;
    const int num_groups = 8;

    // First, compute all max_pooled values and store them
    if (idx < batch_size * out_channels * gn_h * gn_w) {
        const int batch = idx / (out_channels * gn_h * gn_w);
        const int channel = (idx % (out_channels * gn_h * gn_w)) / (gn_h * gn_w);
        const int row = ((idx % (gn_h * gn_w)) / gn_w) * 2;  // Max pool from 34 to 17, so *2
        const int col = (idx % gn_w) * 2;

        float max_val = -INFINITY;
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                const int conv_idx = batch * out_channels * conv_out_h * conv_out_w +
                                    channel * conv_out_h * conv_out_w +
                                    (row + i) * conv_out_w + (col + j);
                
                // Batch norm
                float mean = bn_running_mean[channel];
                float var = bn_running_var[channel];
                float gamma = bn_weight[channel];
                float beta = bn_bias[channel];
                
                float val = conv_out[conv_idx];
                val = gamma * (val - mean) / sqrt(var + eps) + beta;
                
                // Tanh
                val = tanh(val);
                
                max_val = max(max_val, val);
            }
        }
        
        output[idx] = max_val;
    }

    __syncthreads();

    // Now compute group norm
    if (idx < batch_size * out_channels * gn_h * gn_w) {
        const int batch = idx / (out_channels * gn_h * gn_w);
        const int channel = (idx % (out_channels * gn_h * gn_w)) / (gn_h * gn_w);

        const int group = channel / (out_channels / num_groups);
        const int start_channel = group * (out_channels / num_groups);
        const int end_channel = start_channel + (out_channels / num_groups);
        const int elements_per_group = (out_channels / num_groups) * gn_h * gn_w;

        // Step 1: Calculate sum and sum_sq for the group using reduction
        float sum = 0.0f;
        float sum_sq = 0.0f;

        for (int i = 0; i < elements_per_group; i++) {
            int c = start_channel + (i / (gn_h * gn_w));
            int r = (i % (gn_h * gn_w)) / gn_w;
            int w = i % gn_w;

            int output_idx = batch * out_channels * gn_h * gn_w +
                           c * gn_h * gn_w +
                           r * gn_w + w;
            
            float val = output[output_idx];
            sum += val;
            sum_sq += val * val;
        }

        // Step 2: Calculate mean and variance
        float mean = sum / elements_per_group;
        float var = (sum_sq / elements_per_group - mean * mean);

        // Step 3: Normalize and apply linear transform
        float gamma = gn_weight[channel];
        float beta = gn_bias[channel];

        float val = output[idx];
        output[idx] = gamma * (val - mean) / sqrt(var + eps) + beta;
    }
}

extern "C" void fused_post_process_launcher(
    float* output,
    const float* conv_out,
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    const float* gn_weight,
    const float* gn_bias,
    float eps,
    cudaStream_t stream) {
    
    const int total_elements = 512 * 128 * 17 * 17;
    const int blocks = (total_elements + 128 - 1) / 128;

    fused_post_process_kernel<<<blocks, 128, 0, stream>>>(
        output, conv_out, bn_weight, bn_bias, bn_running_mean, bn_running_var,
        gn_weight, gn_bias, eps
    );
}

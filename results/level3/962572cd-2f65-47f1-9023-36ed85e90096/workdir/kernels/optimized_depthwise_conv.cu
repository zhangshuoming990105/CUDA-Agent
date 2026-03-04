#include <cuda_runtime.h>

__global__ void optimized_depthwise_conv_5x5_stride_2_kernel(float* output, const float* input, const float* weight) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 10 * 672 * 112 * 112;

    // Each thread processes 4 output elements
    while (idx < output_size / 4) {
        int base_idx = idx * 4;
        
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        
        for (int i = 0; i < 4; i++) {
            int output_idx = base_idx + i;
            int channel = (output_idx / (112 * 112)) % 672;
            int oh = (output_idx % (112 * 112)) / 112;
            int ow = output_idx % 112;
            
            int in_h = oh * 2;
            int in_w = ow * 2;
            
            // Kernel size 5x5, padding 2
            for (int k = 0; k < 5; k++) {
                int i_h = in_h + k - 2;
                if (i_h >= 0 && i_h < 224) {
                    int row_base = (output_idx / (672 * 112 * 112)) * 672 * 224 * 224 + channel * 224 * 224 + i_h * 224;
                    int w_base = channel * 25 + k * 5;
                    
                    for (int l = 0; l < 5; l++) {
                        int i_w = in_w + l - 2;
                        if (i_w >= 0 && i_w < 224) {
                            sum[i] += input[row_base + i_w] * weight[w_base + l];
                        }
                    }
                }
            }
        }
        
        // Write 4 elements at once
        float4* out_f4 = reinterpret_cast<float4*>(output + base_idx);
        *out_f4 = make_float4(sum[0], sum[1], sum[2], sum[3]);
        
        idx += gridDim.x * 128;
    }
}

extern "C" void optimized_depthwise_conv_launcher(float* output, const float* input, const float* weight, cudaStream_t stream) {
    int total_elements = 10 * 672 * 112 * 112;
    int blocks = (total_elements / 4 + 128 - 1) / 128;
    blocks = min(blocks, 1024 * 32); // Tuned for H20
    
    optimized_depthwise_conv_5x5_stride_2_kernel<<<blocks, 128, 0, stream>>>(output, input, weight);
}

#include <cuda_runtime.h>

__global__ void fused_transposed_conv3d_kernel(
    float* output,
    const float* input,
    const float* weight,
    const float* bias) {
    
    const int batch_size = 4;
    const int in_channels = 32;
    const int out_channels = 32;
    const int kernel_size = 3;
    const int stride = 2;
    const int padding = 1;
    const int groups = 4;
    
    const int in_channels_per_group = in_channels / groups;
    const int out_channels_per_group = out_channels / groups;
    
    const int in_depth = 32;
    const int in_height = 64;
    const int in_width = 128;
    
    const int out_depth = (in_depth - 1) * stride - 2 * padding + kernel_size;
    const int out_height = (in_height - 1) * stride - 2 * padding + kernel_size;
    const int out_width = (in_width - 1) * stride - 2 * padding + kernel_size;
    
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = batch_size * out_channels * out_depth * out_height * out_width;
    
    if (idx < total_elements) {
        int b = idx / (out_channels * out_depth * out_height * out_width);
        int oc = (idx % (out_channels * out_depth * out_height * out_width)) / (out_depth * out_height * out_width);
        int od = ((idx % (out_channels * out_depth * out_height * out_width)) % (out_depth * out_height * out_width)) / (out_height * out_width);
        int oh = (((idx % (out_channels * out_depth * out_height * out_width)) % (out_depth * out_height * out_width)) % (out_height * out_width)) / out_width;
        int ow = (((idx % (out_channels * out_depth * out_height * out_width)) % (out_depth * out_height * out_width)) % (out_height * out_width)) % out_width;
        
        float sum = 0.0f;
        
        int group = oc / out_channels_per_group;
        int oc_g = oc % out_channels_per_group;
        
        int start_ic = group * in_channels_per_group;
        int end_ic = start_ic + in_channels_per_group;
        
        for (int ic = start_ic; ic < end_ic; ic++) {
            for (int k_d = 0; k_d < kernel_size; k_d++) {
                int id = (od + padding - k_d) / stride;
                if ((od + padding - k_d) % stride != 0 || id < 0 || id >= in_depth) continue;
                
                for (int k_h = 0; k_h < kernel_size; k_h++) {
                    int ih = (oh + padding - k_h) / stride;
                    if ((oh + padding - k_h) % stride != 0 || ih < 0 || ih >= in_height) continue;
                    
                    for (int k_w = 0; k_w < kernel_size; k_w++) {
                        int iw = (ow + padding - k_w) / stride;
                        if ((ow + padding - k_w) % stride != 0 || iw < 0 || iw >= in_width) continue;
                        
                        int input_idx = b * in_channels * in_depth * in_height * in_width + 
                                      ic * in_depth * in_height * in_width + 
                                      id * in_height * in_width + 
                                      ih * in_width + 
                                      iw;
                        
                        int weight_idx = ic * out_channels_per_group * kernel_size * kernel_size * kernel_size + 
                                        oc_g * kernel_size * kernel_size * kernel_size + 
                                        k_d * kernel_size * kernel_size + 
                                        k_h * kernel_size + 
                                        k_w;
                        
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }
        
        if (bias != nullptr) {
            sum += bias[oc];
        }
        
        output[idx] = sum;
    }
}

extern "C" void fused_transposed_conv3d_launcher(
    float* output,
    const float* input,
    const float* weight,
    const float* bias,
    cudaStream_t stream) {
    
    int batch_size = 4;
    int out_channels = 32;
    int out_depth = (32 - 1) * 2 - 2 * 1 + 3;
    int out_height = (64 - 1) * 2 - 2 * 1 + 3;
    int out_width = (128 - 1) * 2 - 2 * 1 + 3;
    
    int total_elements = batch_size * out_channels * out_depth * out_height * out_width;
    int blocks = (total_elements + 256 - 1) / 256;
    
    fused_transposed_conv3d_kernel<<<blocks, 256, 0, stream>>>(
        output, input, weight, bias
    );
}
#include <cuda_runtime.h>

__global__ void optimized_conv_kernel(float* output, const float* input, const float* weight, const float* bias) {
    const int block_size = 32;

    int block_x = blockIdx.x;
    int block_y = blockIdx.y;
    int block_z = blockIdx.z;

    int thread_x = threadIdx.x;
    int thread_y = threadIdx.y;

    // Each block processes one output channel and one batch element
    int batch_idx = block_z / 96;
    int output_channel = block_z % 96;

    float sum = 0.0f;

    int output_height = 55;
    int output_width = 55;

    int start_out_h = block_y * block_size + thread_y;
    int start_out_w = block_x * block_size + thread_x;

    if (start_out_h < output_height && start_out_w < output_width && 
        batch_idx < 256 && output_channel < 96) {
        
        int out_h = start_out_h;
        int out_w = start_out_w;
        
        // Calculate input region for this output point
        int start_in_h = out_h * 4 - 2;
        int start_in_w = out_w * 4 - 2;

        float total = 0.0f;
        
        // Base indices
        int input_base = batch_idx * 3 * 224 * 224;
        int weight_base = output_channel * 3 * 11 * 11;

        for (int c = 0; c < 3; c++) {
            int c_input_base = input_base + c * 224 * 224;
            int c_weight_base = weight_base + c * 11 * 11;

            for (int k = 0; k < 11; k++) {
                int in_h = start_in_h + k;
                if (in_h >= 0 && in_h < 224) {
                    int h_input_base = c_input_base + in_h * 224;
                    int k_weight_base = c_weight_base + k * 11;

                    for (int l = 0; l < 11; l++) {
                        int in_w = start_in_w + l;
                        if (in_w >= 0 && in_w < 224) {
                            total += input[h_input_base + in_w] * weight[k_weight_base + l];
                        }
                    }
                }
            }
        }

        int output_idx = batch_idx * 96 * 55 * 55 + output_channel * 55 * 55 + out_h * 55 + out_w;
        output[output_idx] = total + bias[output_channel];
    }
}

extern "C" void optimized_conv_launcher(float* output, const float* input, const float* weight, const float* bias) {
    dim3 block_size(32, 32);
    dim3 grid_size((55 + 32 - 1)/32, (55 + 32 - 1)/32, 256 * 96);
    optimized_conv_kernel<<<grid_size, block_size>>>(output, input, weight, bias);
}

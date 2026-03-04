
#include <cuda_runtime.h>

__global__ void fused_max_pool_conv_forward(const float* input, const float* weight, const float* bias, float* output) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    
    // Each block processes 128 output elements in a batch * c_out * oh
    int batch = idx / (64 * 224 * 224);
    int rem = idx % (64 * 224 * 224);
    int c_out = rem / (224 * 224);
    int spatial_idx = rem % (224 * 224);
    int oh = spatial_idx / 224;
    int ow = spatial_idx % 224;
    
    if (idx < 10 * 64 * 224 * 224) {  // Total output elements
        float sum = 0.0f;
        
        // For each input channel, take max over 3x3 neighborhood then multiply with weight
        for (int c_in = 0; c_in < 480; c_in++) {
            float max_val = -INFINITY;
            
            // 3x3 max pooling for current input channel and spatial location
            for (int kh = 0; kh < 3; kh++) {
                int ih = oh + kh - 1;
                if (ih >= 0 && ih < 224) {
                    for (int kw = 0; kw < 3; kw++) {
                        int iw = ow + kw - 1;
                        if (iw >= 0 && iw < 224) {
                            int input_idx = (batch * 480 + c_in) * 224 * 224 + ih * 224 + iw;
                            float val = input[input_idx];
                            if (val > max_val) {
                                max_val = val;
                            }
                        }
                    }
                }
            }
            
            // Get weight for this input-output channel pair
            int weight_idx = (c_out * 480 + c_in) * 1 * 1;  // 1x1 kernel
            sum += max_val * weight[weight_idx];
        }
        
        // Add bias and write output
        output[idx] = sum + bias[c_out];
    }
}

extern "C" void fused_max_pool_conv_launcher(const float* input, const float* weight, const float* bias, float* output, cudaStream_t stream) {
    int total_output = 10 * 64 * 224 * 224;
    int blocks = (total_output + 127) / 128;  // 128 threads per block
    fused_max_pool_conv_forward<<<blocks, 128, 0, stream>>>(input, weight, bias, output);
}

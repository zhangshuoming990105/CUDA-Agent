#include <cuda_runtime.h>

__global__ void fused_postprocess_fast_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int output_size = 128 * 128 * 63 * 63;
    
    // Use warp/thread-block collaboration for better memory throughput
    __shared__ float sum_smem[256];
    
    while (idx < output_size) {
        int batch = idx / (128 * 63 * 63);
        int channel = (idx % (128 * 63 * 63)) / (63 * 63);
        int oh = ((idx % (128 * 63 * 63)) % (63 * 63)) / 63;
        int ow = ((idx % (128 * 63 * 63)) % (63 * 63)) % 63;
        
        float sum = 0.0f;
        
        // Calculate base indices for the 2x2 pool
        int base_input_batch_channel = batch * 128 * 126 * 126 + channel * 126 * 126;
        
        // Load all 4 elements in a vectorized way if possible
        float vals[4];
        
        vals[0] = input[base_input_batch_channel + (oh * 2 + 0) * 126 + (ow * 2 + 0)];
        vals[1] = input[base_input_batch_channel + (oh * 2 + 0) * 126 + (ow * 2 + 1)];
        vals[2] = input[base_input_batch_channel + (oh * 2 + 1) * 126 + (ow * 2 + 0)];
        vals[3] = input[base_input_batch_channel + (oh * 2 + 1) * 126 + (ow * 2 + 1)];
        
        // Fused operations: subtract 0.5, tanh, subtract 0.2
        for (int i = 0; i < 4; ++i) {
            vals[i] -= 0.5f;
            vals[i] = tanh(vals[i]);
            vals[i] -= 0.2f;
            sum += vals[i];
        }
        
        output[idx] = sum / 4.0f;
        
        idx += gridDim.x * 256;
    }
}

extern "C" void fused_postprocess_fast_launcher(float* output, const float* input) {
    int output_size = 128 * 128 * 63 * 63;
    
    // Use many blocks and smaller threads per block for better occupancy
    int blocks = (output_size + 256 * 128 - 1) / (256 * 128) * 128;
    blocks = blocks > 1024 * 128 ? 1024 * 128 : blocks;
    
    fused_postprocess_fast_kernel<<<1024 * 256, 256>>>(output, input);
}

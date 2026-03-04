
#include <cuda_runtime.h>

__global__ void fused_conv1x1_avgpool_kernel(const float* input, const float* weight, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int output_size = 128 * 64 * 128 * 128;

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
        for (int in_channel = 0; in_channel < 32; in_channel++) {
            float w = weight[(out_channel * 32 + in_channel) * 1 * 1];
            
            float in_val00 = input[(batch * 32 + in_channel) * 256 * 256 + ih0 * 256 + iw0];
            float in_val01 = input[(batch * 32 + in_channel) * 256 * 256 + ih0 * 256 + iw1];
            float in_val10 = input[(batch * 32 + in_channel) * 256 * 256 + ih1 * 256 + iw0];
            float in_val11 = input[(batch * 32 + in_channel) * 256 * 256 + ih1 * 256 + iw1];
            
            sum += (in_val00 + in_val01 + in_val10 + in_val11) * w;
        }

        output[idx] = sum / 4.0f;
    }
}

extern "C" void fused_conv1x1_avgpool_launcher(const float* input, const float* weight, float* output, cudaStream_t stream) {
    int block_size = 256;
    int output_size = 128 * 64 * 128 * 128;
    int num_blocks = (output_size + block_size - 1) / block_size;

    fused_conv1x1_avgpool_kernel<<<num_blocks, block_size, 0, stream>>>(input, weight, output);
}


#include <cuda_runtime.h>

__global__ void conv_1x1_optimized_kernel(const float* input, const float* weight, float* output) {
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    
    const int block_size = 32;
    const int tile_size = 128;
    
    __shared__ float shared_sum[32];
    
    float sum = 0.0f;
    int batch = idx / (64 * (256 / tile_size) * (256 / tile_size));
    int out_channel = (idx % (64 * (256 / tile_size) * (256 / tile_size))) / ((256 / tile_size) * (256 / tile_size));
    int ty = ((idx % ((256 / tile_size) * (256 / tile_size))) / (256 / tile_size)) * tile_size;
    int tx = (idx % (256 / tile_size)) * tile_size;
    
    for (int k = 0; k < 32; k += block_size) {
        shared_sum[tid] = 0.0f;
        __syncthreads();
        
        if (tid + k < 32) {
            float w = weight[(out_channel * 32 + (tid + k)) * 1 * 1];
            
            for (int i = 0; i < tile_size; i++) {
                for (int j = 0; j < tile_size; j++) {
                    float in_val = input[(batch * 32 + (tid + k)) * 256 * 256 + (ty + i) * 256 + tx + j];
                    sum += in_val * w;
                }
            }
        }
        
        __syncthreads();
    }
    
    if (tid == 0) {
        for (int i = 0; i < tile_size; i++) {
            for (int j = 0; j < tile_size; j++) {
                output[(batch * 64 + out_channel) * 256 * 256 + (ty + i) * 256 + tx + j] = sum;
            }
        }
    }
}

extern "C" void conv_1x1_optimized_launcher(const float* input, const float* weight, float* output, cudaStream_t stream) {
    int block_size = 32;
    int num_blocks = 128 * 64 * (256 / 128) * (256 / 128);

    conv_1x1_optimized_kernel<<<num_blocks, block_size, 0, stream>>>(input, weight, output);
}

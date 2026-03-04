#include <cuda_runtime.h>

__global__ void fused_slice_linear_kernel(float* output, const float* lstm_out, const float* weight, const float* bias) {
    int idx = blockIdx.x;  // each block processes one output element (10*10=100 blocks)
    if (idx < 10 * 10) {
        int batch = idx / 10;
        int out_feature = idx % 10;
        
        float sum = 0.0f;
        
        // Each block uses 32 threads to accumulate the sum
        for (int i = threadIdx.x; i < 256; i += 32) {
            float lstm_val = lstm_out[batch * 512 * 256 + (512 - 1) * 256 + i];
            float weight_val = weight[out_feature * 256 + i];
            sum += lstm_val * weight_val;
        }
        
        // Reduce sum across threads in the block
        __shared__ float smem[32];
        smem[threadIdx.x] = sum;
        __syncthreads();
        
        for (int s = 16; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                smem[threadIdx.x] += smem[threadIdx.x + s];
            }
            __syncthreads();
        }
        
        if (threadIdx.x == 0) {
            output[idx] = smem[0] + bias[out_feature];
        }
    }
}

extern "C" void fused_slice_linear_launcher(float* output, const float* lstm_out, const float* weight, const float* bias, cudaStream_t stream) {
    dim3 blocks(100);  // 100 output elements
    dim3 threads(32);  // 32 threads per block
    fused_slice_linear_kernel<<<blocks, threads, 0, stream>>>(output, lstm_out, weight, bias);
}
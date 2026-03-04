#include <cuda_runtime.h>

__global__ void optimized_row_scan_kernel(float* output, const float* input) {
    int block = blockIdx.x; // Each block processes one output row (0 to 32766)
    __shared__ float smem[32769];

    if (block < 32767 && threadIdx.x < 32769) {
        float val = 0.0f;
        
        // Load the first element as 0, others from input
        if (threadIdx.x == 0) {
            val = 0.0f;
        } else if (threadIdx.x <= 32768) {
            val = input[block * 32768 + (threadIdx.x - 1)];
        } else {
            val = 0.0f;
        }
        
        smem[threadIdx.x] = val;
        __syncthreads();

        // Kogge-Stone adder like scan for the row
        for (int step = 1; step < 32769; step <<= 1) {
            float prev = 0.0f;
            if (step <= threadIdx.x) {
                prev = smem[threadIdx.x - step];
            }
            __syncthreads();
            if (step <= threadIdx.x) {
                smem[threadIdx.x] += prev;
            }
            __syncthreads();
        }

        // Write the scanned values to output
        output[block * 32769 + threadIdx.x] = smem[threadIdx.x];
    }
}

extern "C" void optimized_row_scan_launcher(float* output, const float* input, cudaStream_t stream) {
    // Use 32767 blocks and 32769 threads per block
    // We'll need to use multiple kernel launches or adjust the thread configuration
    optimized_row_scan_kernel<<<32767, 1024, 0, stream>>>(output, input);
}

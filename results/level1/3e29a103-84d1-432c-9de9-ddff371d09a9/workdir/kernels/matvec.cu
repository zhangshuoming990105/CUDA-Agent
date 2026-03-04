#include <cuda_runtime.h>

__global__ void matvec_kernel(float* output, const float* A, const float* B) {
    __shared__ float smem[128];

    int idx = blockIdx.x;
    int tid = threadIdx.x;

    smem[tid] = 0.0f;
    __syncthreads();

    if (idx < 2048) {
        float sum = 0.0f;
        const float* row = A + idx * 1048576;

        int vec_size = 4; // Use float4 for vectorization
        for (int k = tid * vec_size; k < 1048576; k += 128 * vec_size) {
            float4 a_val = reinterpret_cast<const float4*>(row)[k / vec_size];
            float4 b_val = reinterpret_cast<const float4*>(B)[k / vec_size];

            sum += a_val.x * b_val.x;
            sum += a_val.y * b_val.y;
            sum += a_val.z * b_val.z;
            sum += a_val.w * b_val.w;
        }

        smem[tid] = sum;
        __syncthreads();

        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) {
                smem[tid] += smem[tid + s];
            }
            __syncthreads();
        }

        output[idx] = smem[0];
    }
}

extern "C" void matvec_launcher(float* output, const float* A, const float* B, cudaStream_t stream) {
    matvec_kernel<<<2048, 128, 0, stream>>>(output, A, B);
}

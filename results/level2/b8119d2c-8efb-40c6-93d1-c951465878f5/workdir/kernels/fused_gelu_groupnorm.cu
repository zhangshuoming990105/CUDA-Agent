#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float gelu_func(float x) {
    const float cdf = 0.5f * (1.0f + erf(x / 1.41421356237309504880f));
    return x * cdf;
}

__global__ void fused_gelu_groupnorm_kernel(
    float* output,
    const float* input,
    const float* gn_weight,
    const float* gn_bias,
    int batch_size,
    int channels,
    int height,
    int width,
    int num_groups) {

    __shared__ float sum_smem[1024];
    __shared__ float sum_sq_smem[1024];

    int tid = threadIdx.x;
    int block_idx = blockIdx.x;

    int batch = block_idx / num_groups;
    int group = block_idx % num_groups;

    int elements_per_group = (channels / num_groups) * height * width;

    float sum_val = 0.0f;
    float sum_sq_val = 0.0f;

    // Step 1: Read input in chunks and accumulate sum/sum_sq
    for (int i = tid; i < elements_per_group; i += 1024) {
        int linear_idx = batch * channels * height * width + 
                       group * (channels / num_groups) * height * width + i;
        float val = gelu_func(input[linear_idx]);
        sum_val += val;
        sum_sq_val += val * val;
    }

    // Step 2: Reduce sum/sum_sq across threads in the block
    sum_smem[tid] = sum_val;
    sum_sq_smem[tid] = sum_sq_val;
    __syncthreads();

    for (int s = 512; s > 0; s >>= 1) {
        if (tid < s) {
            sum_smem[tid] += sum_smem[tid + s];
            sum_sq_smem[tid] += sum_sq_smem[tid + s];
        }
        __syncthreads();
    }

    float mean = sum_smem[0] / static_cast<float>(elements_per_group);
    float var = (sum_sq_smem[0] / static_cast<float>(elements_per_group)) - mean * mean;
    float inv_std = rsqrt(var + 1e-05f);

    // Step 3: Apply group norm to each element
    for (int i = tid; i < elements_per_group; i += 1024) {
        int linear_idx = batch * channels * height * width + 
                       group * (channels / num_groups) * height * width + i;
        int channel = group * (channels / num_groups) + 
                   (i / (height * width));

        float val = gelu_func(input[linear_idx]);
        float gamma = gn_weight[channel];
        float beta = gn_bias[channel];
        output[linear_idx] = gamma * (val - mean) * inv_std + beta;
    }
}

extern "C" void fused_gelu_groupnorm_launcher(
    float* output,
    const float* input,
    const float* gn_weight,
    const float* gn_bias,
    int batch_size,
    int channels,
    int height,
    int width,
    int num_groups,
    cudaStream_t stream) {

    int blocks = batch_size * num_groups;
    fused_gelu_groupnorm_kernel<<<blocks, 1024, 0, stream>>>(
        output, input, gn_weight, gn_bias, batch_size, channels, height, width, num_groups
    );
}

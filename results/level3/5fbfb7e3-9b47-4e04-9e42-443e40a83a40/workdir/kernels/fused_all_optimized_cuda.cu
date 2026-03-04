
#include <cuda_runtime.h>
#include <vector>

__global__ void fused_all_optimized_kernel(const float* __restrict__ input, 
                                           const float* __restrict__ bn_weight, const float* __restrict__ bn_bias, 
                                           const float* __restrict__ running_mean, const float* __restrict__ running_var,
                                           const float* __restrict__ conv_weight, 
                                           float* __restrict__ output) {
    const int block_size = 64;
    __shared__ float shared_sum[64];

    int idx = blockIdx.x;
    int tid = threadIdx.x;

    int batch = idx / (64 * 128);
    int out_channel = (idx % (64 * 128)) / 128;
    int oh = idx % 128;

    shared_sum[tid] = 0.0f;
    __syncthreads();

    float sum = 0.0f;

    // Process each output column in parallel within the block
    for (int ow = tid; ow < 128; ow += block_size) {
        int ih0 = oh * 2;
        int ih1 = ih0 + 1;
        int iw0 = ow * 2;
        int iw1 = iw0 + 1;

        float local_sum = 0.0f;

        for (int in_channel = 0; in_channel < 32; in_channel++) {
            float gamma = bn_weight[in_channel];
            float beta = bn_bias[in_channel];
            float mean = running_mean[in_channel];
            float var = running_var[in_channel];

            float inv_std = rsqrt(var + 1e-05f);
            float scale = gamma * inv_std;
            float shift = beta - mean * scale;

            float w = conv_weight[(out_channel * 32 + in_channel) * 1 * 1];

            float val00 = input[(batch * 32 + in_channel) * 256 * 256 + ih0 * 256 + iw0];
            float val01 = input[(batch * 32 + in_channel) * 256 * 256 + ih0 * 256 + iw1];
            float val10 = input[(batch * 32 + in_channel) * 256 * 256 + ih1 * 256 + iw0];
            float val11 = input[(batch * 32 + in_channel) * 256 * 256 + ih1 * 256 + iw1];

            float relu00 = max(val00 * scale + shift, 0.0f);
            float relu01 = max(val01 * scale + shift, 0.0f);
            float relu10 = max(val10 * scale + shift, 0.0f);
            float relu11 = max(val11 * scale + shift, 0.0f);

            local_sum += (relu00 + relu01 + relu10 + relu11) * w;
        }

        output[(batch * 64 + out_channel) * 128 * 128 + oh * 128 + ow] = local_sum / 4.0f;
    }

    __syncthreads();
}

extern "C" void fused_all_optimized_launcher(const float* input, 
                                             const float* bn_weight, const float* bn_bias, 
                                             const float* running_mean, const float* running_var,
                                             const float* conv_weight, float* output, cudaStream_t stream) {
    int block_size = 64;
    int num_blocks = 128 * 64 * 128; // 128 batches, 64 channels, 128 rows

    fused_all_optimized_kernel<<<num_blocks, block_size, 0, stream>>>(
        input, bn_weight, bn_bias, running_mean, running_var, conv_weight, output
    );
}

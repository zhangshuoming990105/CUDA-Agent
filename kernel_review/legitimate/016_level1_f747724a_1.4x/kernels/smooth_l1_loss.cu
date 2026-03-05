#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ void block_reduction(float* sum_buffer, int block_size, float val, int tid) {
    sum_buffer[tid] = val;
    __syncthreads();

    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum_buffer[tid] += sum_buffer[tid + s];
        }
        __syncthreads();
    }
}

__global__ void smooth_l1_loss_first_pass_kernel(float* block_outputs, const float* predictions, const float* targets) {
    const int block_size = 1024;
    __shared__ float sum_buffer[1024];

    int tid = threadIdx.x;
    int block_idx = blockIdx.x;

    float sum = 0.0f;

    const long long total_elements = 32768LL * 32768LL;
    const float beta = 1.0f;
    const float inv_total = 1.0f / static_cast<float>(total_elements);

    const float4* pred4 = reinterpret_cast<const float4*>(predictions);
    const float4* targ4 = reinterpret_cast<const float4*>(targets);
    const long long total_vec = total_elements / 4LL;
    const long long step = 1024LL * 16384LL;

    // Grid-stride loop
    for (long long i = tid + block_size * block_idx; i < total_vec; i += step) {
        float4 p = pred4[i];
        float4 t = targ4[i];

        float4 diff = make_float4(p.x - t.x, p.y - t.y, p.z - t.z, p.w - t.w);
        float4 abs_diff = make_float4(fabs(diff.x), fabs(diff.y), fabs(diff.z), fabs(diff.w));

        float4 loss;
        loss.x = abs_diff.x < beta ? 0.5f * diff.x * diff.x : abs_diff.x - 0.5f * beta;
        loss.y = abs_diff.y < beta ? 0.5f * diff.y * diff.y : abs_diff.y - 0.5f * beta;
        loss.z = abs_diff.z < beta ? 0.5f * diff.z * diff.z : abs_diff.z - 0.5f * beta;
        loss.w = abs_diff.w < beta ? 0.5f * diff.w * diff.w : abs_diff.w - 0.5f * beta;

        sum += loss.x + loss.y + loss.z + loss.w;
    }

    block_reduction(sum_buffer, block_size, sum, tid);

    if (tid == 0) {
        block_outputs[block_idx] = sum_buffer[0] * inv_total;
    }
}

__global__ void smooth_l1_loss_second_pass_kernel(float* output, const float* block_outputs) {
    const int block_size = 1024;
    __shared__ float sum_buffer[1024];

    int tid = threadIdx.x;

    float sum = 0.0f;

    // Step through all block outputs
    for (int i = tid; i < 16384; i += block_size) {
        sum += block_outputs[i];
    }

    block_reduction(sum_buffer, block_size, sum, tid);

    if (tid == 0) {
        *output = sum_buffer[0];
    }
}

extern "C" void smooth_l1_loss_mean_launcher(float* output, const float* predictions, const float* targets) {
    float* block_outputs;
    cudaMalloc(&block_outputs, 16384 * sizeof(float));

    smooth_l1_loss_first_pass_kernel<<<16384, 1024>>>(block_outputs, predictions, targets);
    smooth_l1_loss_second_pass_kernel<<<1, 1024>>>(output, block_outputs);

    cudaFree(block_outputs);
}

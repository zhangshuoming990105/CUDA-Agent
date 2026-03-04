#include <cuda_runtime.h>

__global__ void fused_batchnorm_relu_maxpool_kernel(const float* input, const float* weight, const float* bias,
                                                    const float* running_mean, const float* running_var,
                                                    float eps, float* output, int batch_size, int channels,
                                                    int height, int width) {
    int tid = blockIdx.x * 128 + threadIdx.x;
    int output_height = height / 2;
    int output_width = width / 2;
    int total_elements = batch_size * channels * output_height * output_width;

    if (tid < total_elements) {
        int b = tid / (channels * output_height * output_width);
        int c = (tid % (channels * output_height * output_width)) / (output_height * output_width);
        int oh = (tid % (output_height * output_width)) / output_width;
        int ow = tid % output_width;

        float inv_std = rsqrt(running_var[c] + eps);
        float w_val = weight[c];
        float b_val = bias[c];
        float m_val = running_mean[c];

        float max_val = -INFINITY;
        
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                int ih = oh * 2 + i;
                int iw = ow * 2 + j;
                int idx = b * channels * height * width + c * height * width + ih * width + iw;
                float x = input[idx];
                
                float val = w_val * (x - m_val) * inv_std + b_val;
                val = val > 0 ? val : 0.0f;
                max_val = max(max_val, val);
            }
        }

        output[tid] = max_val;
    }
}

extern "C" void fused_batchnorm_relu_maxpool_launcher(const float* input, const float* weight, const float* bias,
                                                     const float* running_mean, const float* running_var,
                                                     float eps, float* output, int batch_size, int channels,
                                                     int height, int width, cudaStream_t stream) {
    int output_height = height / 2;
    int output_width = width / 2;
    int total_elements = batch_size * channels * output_height * output_width;
    int blocks = (total_elements + 128 - 1) / 128;

    fused_batchnorm_relu_maxpool_kernel<<<blocks, 128, 0, stream>>>(
        input, weight, bias, running_mean, running_var, eps, output, batch_size, channels, height, width
    );
}

#include <cuda_runtime.h>

__global__ void maxpool_2x2_kernel(float* output, const float* input, int64_t n, int64_t c, int64_t h, int64_t w) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    int output_h = h / 2;
    int output_w = w / 2;
    int total_elements = n * c * output_h * output_w;
    
    while (tid < total_elements) {
        int on = tid / (c * output_h * output_w);
        int oc = (tid % (c * output_h * output_w)) / (output_h * output_w);
        int oh = (tid % (output_h * output_w)) / output_w;
        int ow = tid % output_w;
        
        int ih = oh * 2;
        int iw = ow * 2;
        
        float max_val = input[on * c * h * w + oc * h * w + ih * w + iw];
        max_val = max(max_val, input[on * c * h * w + oc * h * w + ih * w + iw + 1]);
        max_val = max(max_val, input[on * c * h * w + oc * h * w + (ih + 1) * w + iw]);
        max_val = max(max_val, input[on * c * h * w + oc * h * w + (ih + 1) * w + iw + 1]);
        
        output[tid] = max_val;
        tid += 256 * gridDim.x;
    }
}

extern "C" void maxpool_2x2_launcher(float* output, const float* input, int64_t n, int64_t c, int64_t h, int64_t w, cudaStream_t stream) {
    int output_h = h / 2;
    int output_w = w / 2;
    int total_elements = n * c * output_h * output_w;
    int blocks = (total_elements + 256 - 1) / 256;
    maxpool_2x2_kernel<<<blocks, 256, 0, stream>>>(output, input, n, c, h, w);
}

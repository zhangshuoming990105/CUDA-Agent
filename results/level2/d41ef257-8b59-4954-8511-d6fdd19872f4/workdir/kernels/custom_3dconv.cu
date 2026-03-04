#include <cuda_runtime.h>
#include <cmath>

__global__ void custom_3dconv_kernel(float* output, const float* input, const float* weight, const float* bias, const float* sum_tensor) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 128 * 64 * 14 * 62 * 62;
    
    if (idx < output_size) {
        int n = idx / (64 * 14 * 62 * 62);  // batch
        int o = (idx % (64 * 14 * 62 * 62)) / (14 * 62 * 62);  // output channel
        int od = (idx % (14 * 62 * 62)) / (62 * 62);  // output depth
        int oh = ((idx % (14 * 62 * 62)) % (62 * 62)) / 62;  // output height
        int ow = ((idx % (14 * 62 * 62)) % (62 * 62)) % 62;  // output width
        
        float sum = 0.0f;
        
        // Convolution kernel loop
        for (int c = 0; c < 8; c++) {  // input channels
            for (int kd = 0; kd < 3; kd++) {  // kernel depth
                int id = od + kd;  // input depth (since padding=0, kernel needs to fit)
                if (id >= 0 && id < 16) {
                    for (int kh = 0; kh < 3; kh++) {  // kernel height
                        int ih = oh + kh;  // input height
                        if (ih >= 0 && ih < 64) {
                            for (int kw = 0; kw < 3; kw++) {  // kernel width
                                int iw = ow + kw;  // input width
                                if (iw >= 0 && iw < 64) {
                                    int input_idx = n * (8 * 16 * 64 * 64) + c * (16 * 64 * 64) + id * (64 * 64) + ih * 64 + iw;
                                    int weight_idx = o * (8 * 3 * 3 * 3) + c * (3 * 3 * 3) + kd * (3 * 3) + kh * 3 + kw;
                                    sum += input[input_idx] * weight[weight_idx];
                                }
                            }
                        }
                    }
                }
            }
        }
        
        // Add bias
        sum += bias[o];
        
        // LeakyReLU
        float leaky = sum > 0.0f ? sum : 0.2f * sum;
        
        // Add sum tensor
        float added = leaky + sum_tensor[o];
        
        // Clamp
        float clamped = added > 1.0f ? 1.0f : (added < -1.0f ? -1.0f : added);
        
        // Gelu
        float cdf = 0.5f * (1.0f + erf(clamped / 1.41421356237309504880f));
        float gelu_val = clamped * cdf;
        
        output[idx] = gelu_val;
    }
}

extern "C" void custom_3dconv_launcher(float* output, const float* input, const float* weight, const float* bias, const float* sum_tensor, cudaStream_t stream) {
    int blocks = (128 * 64 * 14 * 62 * 62 + 128 - 1) / 128;
    custom_3dconv_kernel<<<blocks, 128, 0, stream>>>(output, input, weight, bias, sum_tensor);
}

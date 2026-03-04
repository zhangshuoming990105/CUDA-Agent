#include <cuda_runtime.h>

__global__ void custom_transposed_conv3d_kernel(const float* input, const float* weight, const float* bias, float* output) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int total_output = 128 * 16 * 31 * 63 * 63;

    while (idx < total_output) {
        int b = idx / (16 * 31 * 63 * 63);
        int oc = (idx % (16 * 31 * 63 * 63)) / (31 * 63 * 63);
        int od = ((idx % (16 * 31 * 63 * 63)) % (31 * 63 * 63)) / (63 * 63);
        int oh = (((idx % (16 * 31 * 63 * 63)) % (31 * 63 * 63)) % (63 * 63)) / 63;
        int ow = (((idx % (16 * 31 * 63 * 63)) % (31 * 63 * 63)) % (63 * 63)) % 63;

        float sum = 0.0f;
        int stride = 2;
        int kernel_size = 3;
        int padding = 1;

        // Calculate the region in input that contributes to this output point
        for (int k = 0; k < kernel_size; k++) {
            int id = od - k + padding;
            if (id >= 0 && id % stride == 0) {
                int iid = id / stride;
                if (iid >= 0 && iid < 16) {
                    for (int h = 0; h < kernel_size; h++) {
                        int ih = oh - h + padding;
                        if (ih >= 0 && ih % stride == 0) {
                            int iiih = ih / stride;
                            if (iiih >= 0 && iiih < 32) {
                                for (int w = 0; w < kernel_size; w++) {
                                    int iw = ow - w + padding;
                                    if (iw >= 0 && iw % stride == 0) {
                                        int iiiw = iw / stride;
                                        if (iiiw >= 0 && iiiw < 32) {
                                            for (int ic = 0; ic < 3; ic++) {
                                                int input_idx = b * 3 * 16 * 32 * 32 +
                                                               ic * 16 * 32 * 32 +
                                                               iid * 32 * 32 +
                                                               iiih * 32 +
                                                               iiiw;

                                                float in_val = input[input_idx];
                                                float w_val = weight[ic * 16 * 3 * 3 * 3 +
                                                                      oc * 3 * 3 * 3 +
                                                                      k * 3 * 3 +
                                                                      h * 3 +
                                                                      w];
                                                sum += in_val * w_val;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (bias) {
            sum += bias[oc];
        }

        output[idx] = sum;

        idx += 128 * gridDim.x;
    }
}

extern "C" void custom_transposed_conv3d_launcher(const float* input, const float* weight, const float* bias, float* output) {
    int blocks = 1024 * 78; // 1024 blocks per SM, 78 SMs
    custom_transposed_conv3d_kernel<<<blocks, 128>>>(input, weight, bias, output);
}

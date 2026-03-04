__global__ void correct_transposed_conv_kernel(float* output, const float* input, const float* weight) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = 8 * 32 * 512 * 1024; // BxCxHxW

    if (idx < total_elements) {
        int batch = idx / (32 * 512 * 1024);
        int out_c = (idx % (32 * 512 * 1024)) / (512 * 1024);
        int out_h = (idx % (512 * 1024)) / 1024;
        int out_w = idx % 1024;

        float sum = 0.0f;
        
        // kernel_size=(3,7), stride=(1,1), padding=(1,3)
        for (int i = 0; i < 3; i++) {  // i is kernel height index (from 0 to 2)
            int ih = out_h + 1 - i;    // p_h=1, s_h=1: ih = oh + p_h - i
            if (ih >= 0 && ih < 512) {
                for (int j = 0; j < 7; j++) { // j is kernel width index (from 0 to 6)
                    int iw = out_w + 3 - j;  // p_w=3, s_w=1: iw = ow + p_w - j
                    if (iw >= 0 && iw < 1024) {
                        // Sum over all input channels k
                        for (int k = 0; k < 32; k++) {
                            // weight shape: (32, 32, 3, 7)
                            // weight[k, out_c, i, j] = weight[(k * 32 + out_c) * 3 * 7 + i * 7 + j]
                            float w = weight[(k * 32 + out_c) * 3 * 7 + i * 7 + j];
                            // input shape: (8, 32, 512, 1024)
                            float in_val = input[(batch * 32 + k) * 512 * 1024 + ih * 1024 + iw];
                            sum += in_val * w;
                        }
                    }
                }
            }
        }
        
        output[idx] = sum;
    }
}

extern "C" void correct_transposed_conv_launcher(float* output, const float* input, const float* weight) {
    int total_elements = 8 * 32 * 512 * 1024;
    int blocks = (total_elements + 255) / 256;
    
    correct_transposed_conv_kernel<<<blocks, 256>>>(output, input, weight);
}
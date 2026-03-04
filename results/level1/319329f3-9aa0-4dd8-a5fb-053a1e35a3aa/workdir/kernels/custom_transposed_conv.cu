__global__ void custom_transposed_conv_kernel(float* output, const float* input, const float* weight) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = 8 * 32 * 512 * 1024;

    if (idx < total_elements) {
        int batch = idx / (32 * 512 * 1024);
        int out_c = (idx % (32 * 512 * 1024)) / (512 * 1024);
        int out_h = (idx % (512 * 1024)) / 1024;
        int out_w = idx % 1024;

        float sum = 0.0f;
        
        // Since kernel_size=(3,7), stride=(1,1), padding=(1,3)
        // For each output element (oh, ow), we need to look at input elements where:
        // ih = oh - k_h + 1 + p_h
        // iw = ow - k_w + 1 + p_w
        // Where k_h ranges from 0 to 2 (kernel height 3), k_w ranges from 0 to 6 (kernel width 7)
        
        for (int k_h = 0; k_h < 3; k_h++) {
            int ih = out_h - k_h + 1; // because p_h=1, so: ih = oh - k_h + 1 + 1 - 1? Wait let me think again
            // Wait for transposed convolution, the formula for input regions contributing to output oh is:
            // oh = ih * s_h - p_h + k_h
            // So solving for ih: ih = (oh + p_h - k_h) / s_h
            // Since s_h=1, ih = oh + p_h - k_h
            int ih_val = out_h + 1 - k_h; // p_h=1, s_h=1
            
            if (ih_val >= 0 && ih_val < 512) {
                for (int k_w = 0; k_w < 7; k_w++) {
                    int iw_val = out_w + 3 - k_w; // p_w=3, s_w=1
                    
                    if (iw_val >= 0 && iw_val < 1024) {
                        // Input channels: for each output channel oc, we need to convolve over all input channels ic
                        for (int ic = 0; ic < 32; ic++) {
                            float w_val = weight[(out_c * 32 + ic) * 3 * 7 + k_h * 7 + k_w];
                            float in_val = input[(batch * 32 + ic) * 512 * 1024 + ih_val * 1024 + iw_val];
                            sum += in_val * w_val;
                        }
                    }
                }
            }
        }
        
        output[idx] = sum;
    }
}

extern "C" void custom_transposed_conv_launcher(float* output, const float* input, const float* weight) {
    int total_elements = 8 * 32 * 512 * 1024;
    int blocks = (total_elements + 255) / 256;
    
    custom_transposed_conv_kernel<<<blocks, 256>>>(output, input, weight);
}
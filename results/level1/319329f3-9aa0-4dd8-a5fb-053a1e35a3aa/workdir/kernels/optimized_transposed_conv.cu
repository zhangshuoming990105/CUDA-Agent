__global__ void optimized_transposed_conv_kernel(float* output, const float* input, const float* weight) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = 8 * 32 * 512 * 1024;

    // Use vectorized loads for better memory bandwidth
    float4* output_f4 = reinterpret_cast<float4*>(output);
    int total_elements_f4 = total_elements / 4;

    if (idx < total_elements_f4) {
        int linear_idx = idx * 4;
        
        int batch = linear_idx / (32 * 512 * 1024);
        int out_c = (linear_idx % (32 * 512 * 1024)) / (512 * 1024);
        int out_h = (linear_idx % (512 * 1024)) / 1024;
        int out_w = linear_idx % 1024;

        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        // Precompute constants
        int batch_base_input = batch * 32 * 512 * 1024;
        int out_c_base_output = out_c * 512 * 1024;
        int out_h_base_output = out_h * 1024;

        for (int k = 0; k < 32; k++) {  // 32 input channels
            int k_base_input = k * 512 * 1024;

            for (int i = 0; i < 3; i++) {  // 3 kernel rows
                int ih = out_h + 1 - i;  // p_h=1, s_h=1
                if (ih >= 0 && ih < 512) {
                    int ih_base_input = ih * 1024;

                    // Load kernel weights for this k and i
                    int kernel_base = (k * 32 + out_c) * 3 * 7 + i * 7;
                    float w0 = weight[kernel_base + 0];  // corresponds to j=0: iw = ow + 3 - 0 = ow + 3
                    float w1 = weight[kernel_base + 1];  // j=1: ow + 2
                    float w2 = weight[kernel_base + 2];  // j=2: ow + 1
                    float w3 = weight[kernel_base + 3];  // j=3: ow
                    float w4 = weight[kernel_base + 4];  // j=4: ow - 1
                    float w5 = weight[kernel_base + 5];  // j=5: ow - 2
                    float w6 = weight[kernel_base + 6];  // j=6: ow - 3

                    // Process 4 consecutive output columns at once
                    for (int ow_offset = 0; ow_offset < 4; ow_offset++) {
                        int ow = out_w + ow_offset;
                        float sum_val = 0.0f;

                        // Check boundary conditions and accumulate
                        int iw = ow + 3; if (iw >= 0 && iw < 1024) sum_val += input[batch_base_input + k_base_input + ih_base_input + iw] * w0;
                        iw = ow + 2; if (iw >= 0 && iw < 1024) sum_val += input[batch_base_input + k_base_input + ih_base_input + iw] * w1;
                        iw = ow + 1; if (iw >= 0 && iw < 1024) sum_val += input[batch_base_input + k_base_input + ih_base_input + iw] * w2;
                        iw = ow;     if (iw >= 0 && iw < 1024) sum_val += input[batch_base_input + k_base_input + ih_base_input + iw] * w3;
                        iw = ow - 1; if (iw >= 0 && iw < 1024) sum_val += input[batch_base_input + k_base_input + ih_base_input + iw] * w4;
                        iw = ow - 2; if (iw >= 0 && iw < 1024) sum_val += input[batch_base_input + k_base_input + ih_base_input + iw] * w5;
                        iw = ow - 3; if (iw >= 0 && iw < 1024) sum_val += input[batch_base_input + k_base_input + ih_base_input + iw] * w6;

                        // Assign to the correct component of sum
                        if (ow_offset == 0) sum.x += sum_val;
                        else if (ow_offset == 1) sum.y += sum_val;
                        else if (ow_offset == 2) sum.z += sum_val;
                        else sum.w += sum_val;
                    }
                }
            }
        }

        // Write the float4 result to output
        output_f4[idx] = sum;
    }
}

extern "C" void optimized_transposed_conv_launcher(float* output, const float* input, const float* weight) {
    int total_elements_f4 = 8 * 32 * 512 * 1024 / 4;
    int blocks = (total_elements_f4 + 255) / 256;

    optimized_transposed_conv_kernel<<<blocks, 256>>>(output, input, weight);
}
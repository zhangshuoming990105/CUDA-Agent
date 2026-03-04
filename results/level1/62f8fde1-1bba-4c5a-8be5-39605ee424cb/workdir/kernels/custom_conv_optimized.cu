
#include <cuda_runtime.h>

__global__ void custom_conv_optimized_kernel(float* output, const float* input, const float* weight) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int vec_elements = 8 * 64 * 508 * 496 / 4;
    
    float4* out_vec = reinterpret_cast<float4*>(output);
    
    while (idx < vec_elements) {
        int linear_out = idx * 4;
        
        int batch = linear_out / (64 * 508 * 496);
        int rem = linear_out % (64 * 508 * 496);
        int out_channel = rem / (508 * 496);
        rem = rem % (508 * 496);
        int out_h = rem / 496;
        int out_w_base = rem % 496;
        
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float w_vals[9];
        
        int weight_base = out_channel * (32 * 5 * 9);
        
        for (int c_in = 0; c_in < 32; c_in++) {
            int c_weight_base = weight_base + c_in * (5 * 9);
            
            for (int k_h = 0; k_h < 5; k_h++) {
                int in_h = out_h - 2 + k_h * 2;
                
                if (in_h >= 0 && in_h < 512) {
                    int input_base = batch * (32 * 512 * 512) + c_in * (512 * 512) + in_h * 512;
                    
                    for (int k_w = 0; k_w < 9; k_w++) {
                        w_vals[k_w] = weight[c_weight_base + k_h * 9 + k_w];
                    }
                    
                    for (int k_w = 0; k_w < 9; k_w++) {
                        int in_w_base = out_w_base - 4 + k_w * 3;
                        float w = w_vals[k_w];
                        
                        if (in_w_base >= 0 && in_w_base + 3 < 512) {
                            float4 in_v = *reinterpret_cast<float4*>(const_cast<float*>(input) + input_base + in_w_base);
                            sum.x += in_v.x * w;
                            sum.y += in_v.y * w;
                            sum.z += in_v.z * w;
                            sum.w += in_v.w * w;
                        } else {
                            if (in_w_base >= 0 && in_w_base < 512) sum.x += input[input_base + in_w_base] * w;
                            if (in_w_base + 1 >= 0 && in_w_base + 1 < 512) sum.y += input[input_base + in_w_base + 1] * w;
                            if (in_w_base + 2 >= 0 && in_w_base + 2 < 512) sum.z += input[input_base + in_w_base + 2] * w;
                            if (in_w_base + 3 >= 0 && in_w_base + 3 < 512) sum.w += input[input_base + in_w_base + 3] * w;
                        }
                    }
                }
            }
        }
        
        out_vec[idx] = sum;
        idx += 256 * 32768;  // Fixed grid size
    }
}

extern "C" void custom_conv_optimized_launcher(float* output, const float* input, const float* weight) {
    custom_conv_optimized_kernel<<<32768, 256>>>(output, input, weight);
}

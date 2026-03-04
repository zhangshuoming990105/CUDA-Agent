
#include <cuda_runtime.h>

__global__ void concatenate_linear_kernel(
    const float* x,          // (batch_size, input_size) = (8, 1024)
    const float* hidden,     // (batch_size, hidden_size) = (8, 256)
    float* output,           // (batch_size, hidden_size) = (8, 256)
    const float* weight,     // (hidden_size, input_size + hidden_size) = (256, 1280)
    const float* bias        // (hidden_size) = (256)
) {
    int idx = blockIdx.x;
    
    // Each block processes one (batch, output_feature) pair
    int batch = idx / 256;
    int out_feature = idx % 256;
    
    float sum = 0.0f;
    
    // Input part (input_size = 1024)
    for (int k = 0; k < 1024; k++) {
        sum += x[batch * 1024 + k] * weight[out_feature * 1280 + k];
    }
    
    // Hidden part (hidden_size = 256)
    for (int k = 0; k < 256; k++) {
        sum += hidden[batch * 256 + k] * weight[out_feature * 1280 + 1024 + k];
    }
    
    // Add bias
    sum += bias[out_feature];
    
    output[batch * 256 + out_feature] = sum;
}

extern "C" void concatenate_linear_launcher(
    const float* x,
    const float* hidden,
    float* output,
    const float* weight,
    const float* bias,
    cudaStream_t stream
) {
    int blocks = 8 * 256;  // batch_size * hidden_size
    concatenate_linear_kernel<<<blocks, 1, 0, stream>>>(x, hidden, output, weight, bias);
}

#include <cuda_runtime.h>
#include <cmath>

__global__ void normalize_kernel(float* output, const float* input, int batch_size, int feature_size, int cluster_size) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    
    if (tid < batch_size * feature_size) {
        int batch = tid / feature_size;
        int feature = tid % feature_size;
        
        float sum = 0.0f;
        for (int k = 0; k < cluster_size; k++) {
            int idx = batch * feature_size * cluster_size + feature * cluster_size + k;
            sum += input[idx] * input[idx];
        }
        float inv_norm = rsqrt(sum + 1e-8);
        
        for (int k = 0; k < cluster_size; k++) {
            int idx = batch * feature_size * cluster_size + feature * cluster_size + k;
            output[idx] = input[idx] * inv_norm;
        }
    }
}

__global__ void flatten_normalize_kernel(float* output, const float* input, int batch_size, int feature_size, int cluster_size) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    
    if (tid < batch_size) {
        float sum = 0.0f;
        int total_elements = feature_size * cluster_size;
        
        // Calculate L2 norm
        for (int i = 0; i < total_elements; i++) {
            int idx = tid * total_elements + i;
            sum += input[idx] * input[idx];
        }
        float inv_norm = rsqrt(sum + 1e-8);
        
        // Normalize each element
        for (int i = 0; i < total_elements; i++) {
            int idx = tid * total_elements + i;
            output[idx] = input[idx] * inv_norm;
        }
    }
}

extern "C" void vlad_normalization_launcher(float* output, const float* input, int batch_size) {
    int feature_size = 512;
    int cluster_size = 32;
    
    int blocks = (batch_size * feature_size + 256 - 1) / 256;
    normalize_kernel<<<blocks, 256>>>(output, input, batch_size, feature_size, cluster_size);
}

extern "C" void flatten_normalization_launcher(float* output, const float* input, int batch_size) {
    int blocks = batch_size;
    flatten_normalize_kernel<<<blocks, 256>>>(output, input, batch_size, 512, 32);
}

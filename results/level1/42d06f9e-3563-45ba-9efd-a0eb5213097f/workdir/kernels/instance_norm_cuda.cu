#include <cuda_runtime.h>

__global__ void instance_norm_kernel(const float* x, float* output) {
    const int batch_size = 112;
    const int features = 64;
    const int height = 512;
    const int width = 512;
    const int spatial_size = height * width;
    
    const int idx = blockIdx.x; // Each block processes one (instance, feature) pair
    
    if (idx < batch_size * features) {
        const int instance = idx / features;
        const int feature = idx % features;
        
        const float* x_instance_feature = x + instance * features * spatial_size + feature * spatial_size;
        
        // Step 1: Compute mean
        float mean = 0.0f;
        for (int i = 0; i < spatial_size; ++i) {
            mean += x_instance_feature[i];
        }
        mean /= spatial_size;
        
        // Step 2: Compute variance
        float var = 0.0f;
        for (int i = 0; i < spatial_size; ++i) {
            float diff = x_instance_feature[i] - mean;
            var += diff * diff;
        }
        var /= spatial_size;
        
        // Step 3: Normalize
        float inv_std = rsqrt(var + 1e-05f); // rsqrt is reciprocal square root
        
        for (int i = 0; i < spatial_size; ++i) {
            output[instance * features * spatial_size + feature * spatial_size + i] =
                (x_instance_feature[i] - mean) * inv_std;
        }
    }
}

extern "C" void instance_norm_launcher(const float* x, float* output) {
    const int blocks = 112 * 64;
    const int threads = 1; // Each block processes one (instance, feature) pair
    instance_norm_kernel<<<blocks, threads>>>(x, output);
}

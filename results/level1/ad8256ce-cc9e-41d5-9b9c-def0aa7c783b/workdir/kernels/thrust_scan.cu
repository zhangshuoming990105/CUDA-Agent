#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/scan.h>

__global__ void copy_input_kernel(float* d_output, const float* d_input) {
    int idx = blockIdx.x * 1024 + threadIdx.x;
    
    if (idx < 32767 * 32769) {
        int row = idx / 32769;
        int col = idx % 32769;
        
        if (col == 0) {
            d_output[idx] = 0.0f;
        } else if (col <= 32768) {
            d_output[idx] = d_input[row * 32768 + col - 1];
        } else {
            d_output[idx] = 0.0f;
        }
    }
}

extern "C" void thrust_scan_launcher(float* d_output, const float* d_input, cudaStream_t stream) {
    int num_rows = 32767;
    int row_size = 32769;
    
    float* d_scan_input;
    cudaMalloc(&d_scan_input, num_rows * row_size * sizeof(float));
    
    // Prepare input for scan: each row starts with 0 followed by input elements
    copy_input_kernel<<<(num_rows * row_size + 1024 - 1)/1024, 1024, 0, stream>>>(d_scan_input, d_input);
    
    // Use thrust for inclusive scan on each row
    thrust::device_ptr<float> d_sinput = thrust::device_pointer_cast(d_scan_input);
    thrust::device_ptr<float> d_soutput = thrust::device_pointer_cast(d_output);
    
    for (int row = 0; row < num_rows; row++) {
        thrust::inclusive_scan(d_sinput + row * row_size,
                              d_sinput + row * row_size + row_size,
                              d_soutput + row * row_size);
    }
    
    cudaFree(d_scan_input);
}

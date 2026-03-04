// Pure cuDNN transpose convolution implementation
#include <cudnn.h>
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <string>

#define CHECK_CUDNN(status) \
    do { \
        cudnnStatus_t err = (status); \
        if (err != CUDNN_STATUS_SUCCESS) { \
            throw std::runtime_error(std::string("cuDNN error: ") + cudnnGetErrorString(err)); \
        } \
    } while(0)

extern "C" void conv_transpose_forward(
    cudnnHandle_t handle,
    const float* input, const float* weight, const float* bias, float* output,
    const int* input_dims, const int* weight_dims, const int* output_dims,
    const int* stride, const int* padding, const int* dilation,
    int ndim, void* workspace, size_t ws_size) {
    
    // Create descriptors
    cudnnTensorDescriptor_t input_desc, output_desc, bias_desc = nullptr;
    cudnnFilterDescriptor_t weight_desc;
    cudnnConvolutionDescriptor_t conv_desc;
    
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&input_desc));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&output_desc));
    CHECK_CUDNN(cudnnCreateFilterDescriptor(&weight_desc));
    CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&conv_desc));
    
    // Calculate strides
    std::vector<int> in_str(ndim), out_str(ndim);
    in_str[ndim-1] = out_str[ndim-1] = 1;
    for (int i = ndim-2; i >= 0; i--) {
        in_str[i] = in_str[i+1] * input_dims[i+1];
        out_str[i] = out_str[i+1] * output_dims[i+1];
    }
    
    // Set descriptors
    CHECK_CUDNN(cudnnSetTensorNdDescriptor(input_desc, CUDNN_DATA_FLOAT, ndim, input_dims, in_str.data()));
    CHECK_CUDNN(cudnnSetTensorNdDescriptor(output_desc, CUDNN_DATA_FLOAT, ndim, output_dims, out_str.data()));
    CHECK_CUDNN(cudnnSetFilterNdDescriptor(weight_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, ndim, weight_dims));
    CHECK_CUDNN(cudnnSetConvolutionNdDescriptor(conv_desc, ndim-2, padding, stride, dilation,
                                                CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    
    const float alpha = 1.0f, beta = 0.0f;
    
    // Transpose convolution uses backward data algorithm
    CHECK_CUDNN(cudnnConvolutionBackwardData(
        handle, &alpha, weight_desc, weight, input_desc, input, conv_desc,
        CUDNN_CONVOLUTION_BWD_DATA_ALGO_0, workspace, ws_size,
        &beta, output_desc, output));
    
    // Add bias if present
    if (bias) {
        CHECK_CUDNN(cudnnCreateTensorDescriptor(&bias_desc));
        std::vector<int> b_dims(ndim, 1), b_str(ndim, 1);
        b_dims[1] = weight_dims[1];  // For transpose conv, output channels are in dim 1
        b_str[0] = weight_dims[1];
        CHECK_CUDNN(cudnnSetTensorNdDescriptor(bias_desc, CUDNN_DATA_FLOAT, ndim, b_dims.data(), b_str.data()));
        
        const float alpha_bias = 1.0f, beta_bias = 1.0f;
        CHECK_CUDNN(cudnnAddTensor(handle, &alpha_bias, bias_desc, bias, &beta_bias, output_desc, output));
        CHECK_CUDNN(cudnnDestroyTensorDescriptor(bias_desc));
    }
    
    // Cleanup
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(input_desc));
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(output_desc));
    CHECK_CUDNN(cudnnDestroyFilterDescriptor(weight_desc));
    CHECK_CUDNN(cudnnDestroyConvolutionDescriptor(conv_desc));
}
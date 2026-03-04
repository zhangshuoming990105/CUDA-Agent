
// Optimized cuDNN convolution implementation - avoids unnecessary data conversions
#include <cudnn.h>
#include <cuda_runtime.h>
#include <vector>
#include <memory>
#include <stdexcept>
#include <string>

#define CHECK_CUDNN(status) \
    do { \
        cudnnStatus_t err = (status); \
        if (err != CUDNN_STATUS_SUCCESS) { \
            throw std::runtime_error(std::string("cuDNN error: ") + cudnnGetErrorString(err)); \
        } \
    } while(0)

struct CudnnDeleter {
    void operator()(cudnnTensorDescriptor_t d) { cudnnDestroyTensorDescriptor(d); }
    void operator()(cudnnFilterDescriptor_t d) { cudnnDestroyFilterDescriptor(d); }
    void operator()(cudnnConvolutionDescriptor_t d) { cudnnDestroyConvolutionDescriptor(d); }
};

extern "C" void conv_cuda_forward_optimized(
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

    // Calculate strides - NCHW format
    std::vector<int> in_str(4), out_str(4);
    
    // NCHW: (N, C, H, W)
    in_str[0] = input_dims[1] * input_dims[2] * input_dims[3]; // N stride
    in_str[1] = input_dims[2] * input_dims[3]; // C stride
    in_str[2] = input_dims[3]; // H stride
    in_str[3] = 1; // W stride
    
    out_str[0] = output_dims[1] * output_dims[2] * output_dims[3]; // N stride
    out_str[1] = output_dims[2] * output_dims[3]; // C stride
    out_str[2] = output_dims[3]; // H stride
    out_str[3] = 1; // W stride

    // Set descriptors - use explicit NCHW format
    CHECK_CUDNN(cudnnSetTensorNdDescriptor(input_desc, CUDNN_DATA_FLOAT, 4, input_dims, in_str.data()));
    CHECK_CUDNN(cudnnSetTensorNdDescriptor(output_desc, CUDNN_DATA_FLOAT, 4, output_dims, out_str.data()));
    
    // Weight format: (out_channels, in_channels, kernel_h, kernel_w)
    CHECK_CUDNN(cudnnSetFilter4dDescriptor(
        weight_desc,
        CUDNN_DATA_FLOAT,
        CUDNN_TENSOR_NCHW,
        weight_dims[0],
        weight_dims[1],
        weight_dims[2],
        weight_dims[3]
    ));

    // Convolution descriptor for 2D
    CHECK_CUDNN(cudnnSetConvolution2dDescriptor(
        conv_desc,
        padding[0], padding[1],  // pad_h, pad_w
        stride[0], stride[1],    // stride_h, stride_w
        dilation[0], dilation[1],// dilation_h, dilation_w
        CUDNN_CROSS_CORRELATION,
        CUDNN_DATA_FLOAT
    ));

    const float alpha = 1.0f, beta = 0.0f;
    
    // Use direct algorithm instead of implicit to avoid conversions
    cudnnConvolutionFwdAlgo_t algo = CUDNN_CONVOLUTION_FWD_ALGO_DIRECT;

    if (bias) {
        CHECK_CUDNN(cudnnCreateTensorDescriptor(&bias_desc));
        std::vector<int> b_dims(4, 1), b_str(4, 1);
        b_dims[1] = weight_dims[0];
        b_str[0] = weight_dims[0];
        CHECK_CUDNN(cudnnSetTensorNdDescriptor(bias_desc, CUDNN_DATA_FLOAT, 4, b_dims.data(), b_str.data()));

        cudnnActivationDescriptor_t act_desc;
        CHECK_CUDNN(cudnnCreateActivationDescriptor(&act_desc));
        CHECK_CUDNN(cudnnSetActivationDescriptor(act_desc, CUDNN_ACTIVATION_IDENTITY, CUDNN_NOT_PROPAGATE_NAN, 0.0));

        CHECK_CUDNN(cudnnConvolutionBiasActivationForward(
            handle, &alpha, input_desc, input, weight_desc, weight, conv_desc, algo, workspace, ws_size,
            &beta, output_desc, output, bias_desc, bias, act_desc, output_desc, output));

        CHECK_CUDNN(cudnnDestroyActivationDescriptor(act_desc));
        CHECK_CUDNN(cudnnDestroyTensorDescriptor(bias_desc));
    } else {
        CHECK_CUDNN(cudnnConvolutionForward(
            handle, &alpha, input_desc, input, weight_desc, weight, conv_desc, algo,
            workspace, ws_size, &beta, output_desc, output));
    }

    // Cleanup
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(input_desc));
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(output_desc));
    CHECK_CUDNN(cudnnDestroyFilterDescriptor(weight_desc));
    CHECK_CUDNN(cudnnDestroyConvolutionDescriptor(conv_desc));
}

extern "C" size_t conv_cuda_workspace_size_optimized(
    cudnnHandle_t handle, const int* input_dims, const int* weight_dims,
    const int* output_dims, const int* stride, const int* padding,
    const int* dilation, int ndim) {

    cudnnTensorDescriptor_t in_d, out_d;
    cudnnFilterDescriptor_t w_d;
    cudnnConvolutionDescriptor_t c_d;

    CHECK_CUDNN(cudnnCreateTensorDescriptor(&in_d));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&out_d));
    CHECK_CUDNN(cudnnCreateFilterDescriptor(&w_d));
    CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&c_d));

    // Calculate strides - NCHW format
    std::vector<int> in_str(4), out_str(4);
    
    // NCHW: (N, C, H, W)
    in_str[0] = input_dims[1] * input_dims[2] * input_dims[3]; // N stride
    in_str[1] = input_dims[2] * input_dims[3]; // C stride
    in_str[2] = input_dims[3]; // H stride
    in_str[3] = 1; // W stride
    
    out_str[0] = output_dims[1] * output_dims[2] * output_dims[3]; // N stride
    out_str[1] = output_dims[2] * output_dims[3]; // C stride
    out_str[2] = output_dims[3]; // H stride
    out_str[3] = 1; // W stride

    // Set descriptors - use explicit NCHW format
    CHECK_CUDNN(cudnnSetTensorNdDescriptor(in_d, CUDNN_DATA_FLOAT, 4, input_dims, in_str.data()));
    CHECK_CUDNN(cudnnSetTensorNdDescriptor(out_d, CUDNN_DATA_FLOAT, 4, output_dims, out_str.data()));
    
    // Weight format: (out_channels, in_channels, kernel_h, kernel_w)
    CHECK_CUDNN(cudnnSetFilter4dDescriptor(
        w_d,
        CUDNN_DATA_FLOAT,
        CUDNN_TENSOR_NCHW,
        weight_dims[0],
        weight_dims[1],
        weight_dims[2],
        weight_dims[3]
    ));

    // Convolution descriptor for 2D
    CHECK_CUDNN(cudnnSetConvolution2dDescriptor(
        c_d,
        padding[0], padding[1],  // pad_h, pad_w
        stride[0], stride[1],    // stride_h, stride_w
        dilation[0], dilation[1],// dilation_h, dilation_w
        CUDNN_CROSS_CORRELATION,
        CUDNN_DATA_FLOAT
    ));

    size_t ws_size;
    CHECK_CUDNN(cudnnGetConvolutionForwardWorkspaceSize(
        handle, in_d, w_d, c_d, out_d, CUDNN_CONVOLUTION_FWD_ALGO_DIRECT, &ws_size));

    CHECK_CUDNN(cudnnDestroyTensorDescriptor(in_d));
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(out_d));
    CHECK_CUDNN(cudnnDestroyFilterDescriptor(w_d));
    CHECK_CUDNN(cudnnDestroyConvolutionDescriptor(c_d));

    return ws_size;
}
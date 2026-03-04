// Pure cuDNN convolution implementation with relu fusion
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

extern "C" void conv_with_relu_cuda_forward(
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
    cudnnConvolutionFwdAlgo_t algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;

    if (bias) {
        CHECK_CUDNN(cudnnCreateTensorDescriptor(&bias_desc));
        std::vector<int> b_dims(ndim, 1), b_str(ndim, 1);
        b_dims[1] = weight_dims[0];
        b_str[0] = weight_dims[0];
        CHECK_CUDNN(cudnnSetTensorNdDescriptor(bias_desc, CUDNN_DATA_FLOAT, ndim, b_dims.data(), b_str.data()));

        cudnnActivationDescriptor_t act_desc;
        CHECK_CUDNN(cudnnCreateActivationDescriptor(&act_desc));
        CHECK_CUDNN(cudnnSetActivationDescriptor(act_desc, CUDNN_ACTIVATION_RELU, CUDNN_NOT_PROPAGATE_NAN, 0.0));

        CHECK_CUDNN(cudnnConvolutionBiasActivationForward(
            handle, &alpha, input_desc, input, weight_desc, weight, conv_desc, algo, workspace, ws_size,
            &beta, output_desc, output, bias_desc, bias, act_desc, output_desc, output));

        CHECK_CUDNN(cudnnDestroyActivationDescriptor(act_desc));
        CHECK_CUDNN(cudnnDestroyTensorDescriptor(bias_desc));
    } else {
        // If no bias, we still want to apply relu after convolution
        CHECK_CUDNN(cudnnConvolutionForward(
            handle, &alpha, input_desc, input, weight_desc, weight, conv_desc, algo,
            workspace, ws_size, &beta, output_desc, output));

        // Apply relu
        cudnnActivationDescriptor_t act_desc;
        CHECK_CUDNN(cudnnCreateActivationDescriptor(&act_desc));
        CHECK_CUDNN(cudnnSetActivationDescriptor(act_desc, CUDNN_ACTIVATION_RELU, CUDNN_NOT_PROPAGATE_NAN, 0.0));
        CHECK_CUDNN(cudnnActivationForward(handle, act_desc, &alpha, output_desc, output, &beta, output_desc, output));
        CHECK_CUDNN(cudnnDestroyActivationDescriptor(act_desc));
    }

    // Cleanup
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(input_desc));
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(output_desc));
    CHECK_CUDNN(cudnnDestroyFilterDescriptor(weight_desc));
    CHECK_CUDNN(cudnnDestroyConvolutionDescriptor(conv_desc));
}

extern "C" size_t conv_with_relu_cuda_workspace_size(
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

    std::vector<int> in_s(ndim), out_s(ndim);
    in_s[ndim-1] = out_s[ndim-1] = 1;
    for (int i = ndim-2; i >= 0; i--) {
        in_s[i] = in_s[i+1] * input_dims[i+1];
        out_s[i] = out_s[i+1] * output_dims[i+1];
    }

    CHECK_CUDNN(cudnnSetTensorNdDescriptor(in_d, CUDNN_DATA_FLOAT, ndim, input_dims, in_s.data()));
    CHECK_CUDNN(cudnnSetTensorNdDescriptor(out_d, CUDNN_DATA_FLOAT, ndim, output_dims, out_s.data()));
    CHECK_CUDNN(cudnnSetFilterNdDescriptor(w_d, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, ndim, weight_dims));
    CHECK_CUDNN(cudnnSetConvolutionNdDescriptor(c_d, ndim-2, padding, stride, dilation,
                                                CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));

    size_t ws_size;
    CHECK_CUDNN(cudnnGetConvolutionForwardWorkspaceSize(
        handle, in_d, w_d, c_d, out_d, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, &ws_size));

    CHECK_CUDNN(cudnnDestroyTensorDescriptor(in_d));
    CHECK_CUDNN(cudnnDestroyTensorDescriptor(out_d));
    CHECK_CUDNN(cudnnDestroyFilterDescriptor(w_d));
    CHECK_CUDNN(cudnnDestroyConvolutionDescriptor(c_d));

    return ws_size;
}

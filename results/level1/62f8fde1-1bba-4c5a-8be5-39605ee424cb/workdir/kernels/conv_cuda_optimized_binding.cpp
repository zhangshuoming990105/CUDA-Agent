
// Optimized PyTorch binding for cuDNN convolution (fixed 4D NCHW)
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <ATen/cudnn/Handle.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include "../binding_registry.h"

extern "C" void conv_cuda_forward_optimized(
    cudnnHandle_t handle,
    const float* input, const float* weight, const float* bias, float* output,
    const int* input_dims, const int* weight_dims, const int* output_dims,
    const int* stride, const int* padding, const int* dilation,
    int ndim, void* workspace, size_t ws_size);

extern "C" size_t conv_cuda_workspace_size_optimized(
    cudnnHandle_t handle, const int* input_dims, const int* weight_dims,
    const int* output_dims, const int* stride, const int* padding,
    const int* dilation, int ndim);

torch::Tensor conv_cuda_optimized(torch::Tensor input, torch::Tensor weight,
                                   std::optional<torch::Tensor> bias,
                                   const std::vector<int>& stride,
                                   const std::vector<int>& padding,
                                   const std::vector<int>& dilation) {
    
    // Input validation - must be 4D NCHW
    TORCH_CHECK(input.ndimension() == 4 && input.is_cuda() && input.scalar_type() == torch::kFloat32,
               "Input must be 4D CUDA float32 NCHW tensor");
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kFloat32 && weight.ndimension() == 4,
               "Weight must be 4D CUDA float32 tensor");
    if (bias) {
        TORCH_CHECK(bias->is_cuda() && bias->scalar_type() == torch::kFloat32 &&
                   bias->ndimension() == 1 && bias->numel() == weight.size(0),
                   "Bias must be 1D CUDA float32 tensor matching output channels");
    }

    cudnnHandle_t handle = at::native::getCudnnHandle();

    // Prepare dimension arrays (fixed 4D)
    std::vector<int> in_dims = {
        static_cast<int>(input.size(0)),  // N
        static_cast<int>(input.size(1)),  // C
        static_cast<int>(input.size(2)),  // H
        static_cast<int>(input.size(3))   // W
    };

    std::vector<int> w_dims = {
        static_cast<int>(weight.size(0)),  // out_channels
        static_cast<int>(weight.size(1)),  // in_channels
        static_cast<int>(weight.size(2)),  // kernel_h
        static_cast<int>(weight.size(3))   // kernel_w
    };

    // Calculate output dims using cuDNN
    std::vector<int> out_dims(4);
    {
        cudnnTensorDescriptor_t in_d, out_d;
        cudnnFilterDescriptor_t w_d;
        cudnnConvolutionDescriptor_t c_d;
        cudnnCreateTensorDescriptor(&in_d);
        cudnnCreateFilterDescriptor(&w_d);
        cudnnCreateConvolutionDescriptor(&c_d);

        // Calculate strides - NCHW format
        std::vector<int> in_str(4);
        in_str[0] = in_dims[1] * in_dims[2] * in_dims[3]; // N stride
        in_str[1] = in_dims[2] * in_dims[3]; // C stride
        in_str[2] = in_dims[3]; // H stride
        in_str[3] = 1; // W stride

        // Set descriptors - use explicit NCHW format
        cudnnSetTensorNdDescriptor(in_d, CUDNN_DATA_FLOAT, 4, in_dims.data(), in_str.data());
        
        // Weight format: (out_channels, in_channels, kernel_h, kernel_w)
        cudnnSetFilter4dDescriptor(
            w_d,
            CUDNN_DATA_FLOAT,
            CUDNN_TENSOR_NCHW,
            w_dims[0],
            w_dims[1],
            w_dims[2],
            w_dims[3]
        );

        // Convolution descriptor for 2D
        cudnnSetConvolution2dDescriptor(
            c_d,
            padding[0], padding[1],  // pad_h, pad_w
            stride[0], stride[1],    // stride_h, stride_w
            dilation[0], dilation[1],// dilation_h, dilation_w
            CUDNN_CROSS_CORRELATION,
            CUDNN_DATA_FLOAT
        );
        
        cudnnGetConvolution2dForwardOutputDim(c_d, in_d, w_d,
                                              &out_dims[0], &out_dims[1], 
                                              &out_dims[2], &out_dims[3]);

        cudnnDestroyTensorDescriptor(in_d);
        cudnnDestroyFilterDescriptor(w_d);
        cudnnDestroyConvolutionDescriptor(c_d);
    }

    // Create output tensor
    std::vector<long> out_dims_long(out_dims.begin(), out_dims.end());
    torch::Tensor output = torch::empty(out_dims_long, input.options());

    // Get workspace
    size_t ws_size = conv_cuda_workspace_size_optimized(handle, in_dims.data(), w_dims.data(),
                                                      out_dims.data(), stride.data(), padding.data(),
                                                      dilation.data(), 4);
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(ws_size);

    // Call optimized implementation
    conv_cuda_forward_optimized(handle,
                              input.data_ptr<float>(),
                              weight.data_ptr<float>(),
                              bias ? bias->data_ptr<float>() : nullptr,
                              output.data_ptr<float>(),
                              in_dims.data(), w_dims.data(), out_dims.data(),
                              stride.data(), padding.data(), dilation.data(),
                              4, workspace.get(), ws_size);

    return output;
}

void register_conv_cuda_optimized(pybind11::module& m) {
    m.def("conv_forward_optimized", &conv_cuda_optimized, "Optimized CuDNN Convolution Forward (fixed 4D NCHW)",
          py::arg("input"), py::arg("weight"), py::arg("bias") = torch::Tensor(),
          py::arg("stride"), py::arg("padding"), py::arg("dilation"));
}

REGISTER_BINDING(conv_cuda_optimized, register_conv_cuda_optimized);
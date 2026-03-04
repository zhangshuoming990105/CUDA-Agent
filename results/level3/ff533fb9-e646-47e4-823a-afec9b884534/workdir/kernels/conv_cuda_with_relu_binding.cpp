// PyTorch binding for cuDNN convolution with relu fusion
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <ATen/cudnn/Handle.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include "../binding_registry.h"

extern "C" void conv_with_relu_cuda_forward(
    cudnnHandle_t handle,
    const float* input, const float* weight, const float* bias, float* output,
    const int* input_dims, const int* weight_dims, const int* output_dims,
    const int* stride, const int* padding, const int* dilation,
    int ndim, void* workspace, size_t ws_size);

extern "C" size_t conv_with_relu_cuda_workspace_size(
    cudnnHandle_t handle, const int* input_dims, const int* weight_dims,
    const int* output_dims, const int* stride, const int* padding,
    const int* dilation, int ndim);

torch::Tensor conv_with_relu_cuda(torch::Tensor input, torch::Tensor weight,
                                   std::optional<torch::Tensor> bias,
                                   const std::vector<int>& stride,
                                   const std::vector<int>& padding,
                                   const std::vector<int>& dilation) {
    // Handle 3D by expanding to 4D
    if (input.ndimension() == 3) {
        return conv_with_relu_cuda(input.unsqueeze(-2), weight.unsqueeze(-2), bias,
                                   {1, stride[0]}, {0, padding[0]}, {1, dilation[0]}).squeeze(-2);
    }

    TORCH_CHECK(input.ndimension() >= 4 && input.is_cuda() && input.scalar_type() == torch::kFloat32);
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kFloat32);
    if (bias) {
        TORCH_CHECK(bias->is_cuda() && bias->scalar_type() == torch::kFloat32 &&
                   bias->ndimension() == 1 && bias->numel() == weight.size(0));
    }

    cudnnHandle_t handle = at::native::getCudnnHandle();
    int ndim = input.ndimension();

    // Prepare dimension arrays
    std::vector<int> in_dims(input.sizes().begin(), input.sizes().end());
    std::vector<int> w_dims(weight.sizes().begin(), weight.sizes().end());

    // Calculate output dims using cuDNN
    std::vector<int> out_dims(ndim);
    {
        cudnnTensorDescriptor_t in_d, out_d;
        cudnnFilterDescriptor_t w_d;
        cudnnConvolutionDescriptor_t c_d;
        cudnnCreateTensorDescriptor(&in_d);
        cudnnCreateFilterDescriptor(&w_d);
        cudnnCreateConvolutionDescriptor(&c_d);

        std::vector<int> in_s(ndim);
        in_s[ndim-1] = 1;
        for (int i = ndim-2; i >= 0; i--) in_s[i] = in_s[i+1] * in_dims[i+1];

        cudnnSetTensorNdDescriptor(in_d, CUDNN_DATA_FLOAT, ndim, in_dims.data(), in_s.data());
        cudnnSetFilterNdDescriptor(w_d, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, ndim, w_dims.data());
        cudnnSetConvolutionNdDescriptor(c_d, ndim-2, padding.data(), stride.data(),
                                        dilation.data(), CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);
        cudnnGetConvolutionNdForwardOutputDim(c_d, in_d, w_d, ndim, out_dims.data());

        cudnnDestroyTensorDescriptor(in_d);
        cudnnDestroyFilterDescriptor(w_d);
        cudnnDestroyConvolutionDescriptor(c_d);
    }

    TORCH_CHECK(out_dims[0] == input.size(0) && out_dims[1] == weight.size(0));

    // Create output tensor
    std::vector<long> out_dims_long(out_dims.begin(), out_dims.end());
    torch::Tensor output = torch::empty(out_dims_long, input.options());

    // Get workspace
    size_t ws_size = conv_with_relu_cuda_workspace_size(handle, in_dims.data(), w_dims.data(),
                                                       out_dims.data(), stride.data(), padding.data(),
                                                       dilation.data(), ndim);
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(ws_size);

    // Call implementation
    conv_with_relu_cuda_forward(handle,
                               input.data_ptr<float>(),
                               weight.data_ptr<float>(),
                               bias ? bias->data_ptr<float>() : nullptr,
                               output.data_ptr<float>(),
                               in_dims.data(), w_dims.data(), out_dims.data(),
                               stride.data(), padding.data(), dilation.data(),
                               ndim, workspace.get(), ws_size);

    return output;
}

void register_conv_with_relu_cuda(pybind11::module& m) {
    m.def("conv_with_relu_forward", &conv_with_relu_cuda, "CuDNN Convolution with ReLU Forward",
          py::arg("input"), py::arg("weight"), py::arg("bias") = torch::Tensor(),
          py::arg("stride"), py::arg("padding"), py::arg("dilation"));
}

REGISTER_BINDING(conv_with_relu_cuda, register_conv_with_relu_cuda);

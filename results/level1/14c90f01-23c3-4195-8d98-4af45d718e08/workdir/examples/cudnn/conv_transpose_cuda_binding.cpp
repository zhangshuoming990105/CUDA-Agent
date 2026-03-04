// PyTorch binding for cuDNN transpose convolution
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <ATen/cudnn/Handle.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include "../../binding_registry.h"

extern "C" void conv_transpose_forward(
    cudnnHandle_t handle,
    const float* input, const float* weight, const float* bias, float* output,
    const int* input_dims, const int* weight_dims, const int* output_dims,
    const int* stride, const int* padding, const int* dilation,
    int ndim, void* workspace, size_t ws_size);

torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight,
                                  std::optional<torch::Tensor> bias,
                                  const std::vector<int>& stride,
                                  const std::vector<int>& padding,
                                  const std::vector<int>& output_padding,
                                  const std::vector<int>& dilation) {
    
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kFloat32);
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kFloat32);
    if (bias) {
        TORCH_CHECK(bias->is_cuda() && bias->scalar_type() == torch::kFloat32 &&
                   bias->ndimension() == 1 && bias->numel() == weight.size(1));
    }
    
    int ndim = input.ndimension();
    std::vector<int> in_dims(input.sizes().begin(), input.sizes().end());
    std::vector<int> w_dims(weight.sizes().begin(), weight.sizes().end());
    
    // Calculate output dimensions for transpose convolution
    std::vector<long> out_dims{input.size(0), weight.size(1)};
    for (size_t i = 0; i < stride.size(); i++) {
        out_dims.push_back((in_dims[i+2] - 1) * stride[i] + 
                          dilation[i] * (w_dims[i+2] - 1) + 1 - 
                          2 * padding[i] + output_padding[i]);
    }
    
    torch::Tensor output = torch::empty(out_dims, input.options());
    std::vector<int> out_dims_int(out_dims.begin(), out_dims.end());
    
    // Get workspace size
    cudnnHandle_t handle = at::native::getCudnnHandle();
    size_t ws_size = 0;
    {
        cudnnTensorDescriptor_t in_d, out_d;
        cudnnFilterDescriptor_t w_d;
        cudnnConvolutionDescriptor_t c_d;
        cudnnCreateTensorDescriptor(&in_d);
        cudnnCreateTensorDescriptor(&out_d);
        cudnnCreateFilterDescriptor(&w_d);
        cudnnCreateConvolutionDescriptor(&c_d);
        
        std::vector<int> in_s(ndim), out_s(ndim);
        in_s[ndim-1] = out_s[ndim-1] = 1;
        for (int i = ndim-2; i >= 0; i--) {
            in_s[i] = in_s[i+1] * in_dims[i+1];
            out_s[i] = out_s[i+1] * out_dims_int[i+1];
        }
        
        cudnnSetTensorNdDescriptor(in_d, CUDNN_DATA_FLOAT, ndim, in_dims.data(), in_s.data());
        cudnnSetTensorNdDescriptor(out_d, CUDNN_DATA_FLOAT, ndim, out_dims_int.data(), out_s.data());
        cudnnSetFilterNdDescriptor(w_d, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, ndim, w_dims.data());
        cudnnSetConvolutionNdDescriptor(c_d, ndim-2, padding.data(), stride.data(),
                                        dilation.data(), CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);
        cudnnGetConvolutionBackwardDataWorkspaceSize(handle, w_d, in_d, c_d, out_d,
                                                     CUDNN_CONVOLUTION_BWD_DATA_ALGO_0, &ws_size);
        
        cudnnDestroyTensorDescriptor(in_d);
        cudnnDestroyTensorDescriptor(out_d);
        cudnnDestroyFilterDescriptor(w_d);
        cudnnDestroyConvolutionDescriptor(c_d);
    }
    
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(ws_size);
    
    // Call implementation
    conv_transpose_forward(handle,
                          input.data_ptr<float>(),
                          weight.data_ptr<float>(),
                          bias ? bias->data_ptr<float>() : nullptr,
                          output.data_ptr<float>(),
                          in_dims.data(), w_dims.data(), out_dims_int.data(),
                          stride.data(), padding.data(), dilation.data(),
                          ndim, workspace.get(), ws_size);
    
    return output;
}

void register_conv_transpose_cuda(pybind11::module& m) {
    m.def("conv_transpose_forward", &conv_transpose_cuda,
          "CuDNN Transposed Convolution Forward",
          py::arg("input"), py::arg("weight"), py::arg("bias") = torch::Tensor(),
          py::arg("stride"), py::arg("padding"), py::arg("output_padding"), py::arg("dilation"));
}

REGISTER_BINDING(conv_transpose_cuda, register_conv_transpose_cuda);

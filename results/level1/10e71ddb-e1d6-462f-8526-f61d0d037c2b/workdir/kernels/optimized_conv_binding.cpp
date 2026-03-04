
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void optimized_conv_launcher(float* output, const float* input, const float* weight, const float* bias);

torch::Tensor optimized_conv_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    
    auto output = torch::empty({256, 96, 55, 55}, input.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    optimized_conv_launcher(output.data_ptr<float>(), input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>());
    return output;
}

void register_optimized_conv(pybind11::module& m) {
    m.def("optimized_conv_forward", &optimized_conv_forward, "Optimized CUDA Convolution Forward",
          py::arg("input"), py::arg("weight"), py::arg("bias"));
}

REGISTER_BINDING(optimized_conv, register_optimized_conv);

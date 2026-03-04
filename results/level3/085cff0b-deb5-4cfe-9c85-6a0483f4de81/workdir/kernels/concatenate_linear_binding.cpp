
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void concatenate_linear_launcher(
    const float* x,
    const float* hidden,
    float* output,
    const float* weight,
    const float* bias,
    cudaStream_t stream
);

torch::Tensor concatenate_linear_forward(
    torch::Tensor x,
    torch::Tensor hidden,
    torch::Tensor output,
    torch::Tensor weight,
    torch::Tensor bias
) {
    // Input validation
    TORCH_CHECK(x.is_cuda(), "Input x must be a CUDA tensor");
    TORCH_CHECK(hidden.is_cuda(), "Input hidden must be a CUDA tensor");
    TORCH_CHECK(output.is_cuda(), "Output must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(hidden.dtype() == torch::kFloat32, "hidden must be float32");
    TORCH_CHECK(output.dtype() == torch::kFloat32, "output must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "bias must be float32");
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    concatenate_linear_launcher(
        x.data_ptr<float>(),
        hidden.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_concatenate_linear(pybind11::module& m) {
    m.def("concatenate_linear_forward", &concatenate_linear_forward,
          "Concatenate input and hidden, then apply linear layer",
          py::arg("x"),
          py::arg("hidden"),
          py::arg("output"),
          py::arg("weight"),
          py::arg("bias"));
}

REGISTER_BINDING(concatenate_linear, register_concatenate_linear);

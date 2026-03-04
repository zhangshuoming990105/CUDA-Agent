#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_relu_launcher(float* output, const float* input, const float* bias, int batch_size, int features, cudaStream_t stream);

torch::Tensor fused_bias_relu_forward(torch::Tensor input, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(input.size(1) == bias.size(0), "Input features must match bias size");

    auto output = torch::empty_like(input);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_bias_relu_launcher(output.data_ptr<float>(), input.data_ptr<float>(), bias.data_ptr<float>(), input.size(0), input.size(1), stream);

    return output;
}

void register_fused_bias_relu(pybind11::module& m) {
    m.def("fused_bias_relu_forward", &fused_bias_relu_forward,
          "Fused bias addition and ReLU forward",
          py::arg("input"),
          py::arg("bias"));
}

REGISTER_BINDING(fused_bias_relu, register_fused_bias_relu);

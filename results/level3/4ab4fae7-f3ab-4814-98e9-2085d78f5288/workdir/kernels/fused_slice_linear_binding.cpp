#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_slice_linear_launcher(float* output, const float* lstm_out, const float* weight, const float* bias, cudaStream_t stream);

torch::Tensor fused_slice_linear_forward(torch::Tensor lstm_out, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(lstm_out.is_cuda(), "lstm_out must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(lstm_out.is_contiguous(), "lstm_out must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(lstm_out.dtype() == torch::kFloat32, "lstm_out must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "bias must be float32");

    auto output = torch::empty({10, 10}, lstm_out.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_slice_linear_launcher(output.data_ptr<float>(), lstm_out.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), stream);

    return output;
}

void register_fused_slice_linear(pybind11::module& m) {
    m.def("fused_slice_linear_forward", &fused_slice_linear_forward,
          "Fused slice last sequence and linear layer",
          py::arg("lstm_out"),
          py::arg("weight"),
          py::arg("bias"));
}

REGISTER_BINDING(fused_slice_linear, register_fused_slice_linear);
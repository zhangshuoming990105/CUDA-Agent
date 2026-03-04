#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void exclusive_cumsum_launcher(float* output, const float* input, cudaStream_t stream);

void exclusive_cumsum_forward(torch::Tensor input, torch::Tensor output) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(input.size(0) == 32768 && input.size(1) == 32768, "Input must be (32768, 32768)");

    TORCH_CHECK(output.is_cuda(), "Output must be a CUDA tensor");
    TORCH_CHECK(output.is_contiguous(), "Output must be contiguous");
    TORCH_CHECK(output.dtype() == torch::kFloat32, "Output must be float32");
    TORCH_CHECK(output.dim() == 2, "Output must be 2D");
    TORCH_CHECK(output.size(0) == 32767 && output.size(1) == 32769, "Output must be (32767, 32769)");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    exclusive_cumsum_launcher(output.data_ptr<float>(), input.data_ptr<float>(), stream);
}

void register_exclusive_cumsum(pybind11::module& m) {
    m.def("exclusive_cumsum_forward", &exclusive_cumsum_forward,
          "Exclusive cumulative sum forward",
          py::arg("input"),
          py::arg("output"));
}

REGISTER_BINDING(exclusive_cumsum, register_exclusive_cumsum);

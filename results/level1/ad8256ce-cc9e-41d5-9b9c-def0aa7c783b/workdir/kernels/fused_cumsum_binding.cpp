#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_cumsum_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor fused_cumsum_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty({32767, 32769}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_cumsum_launcher(output.data_ptr<float>(), input.data_ptr<float>(), stream);

    return output;
}

void register_fused_cumsum(pybind11::module& m) {
    m.def("fused_cumsum_forward", &fused_cumsum_forward,
          "Fused exclusive cumulative sum forward",
          py::arg("input"));
}

REGISTER_BINDING(fused_cumsum, register_fused_cumsum);

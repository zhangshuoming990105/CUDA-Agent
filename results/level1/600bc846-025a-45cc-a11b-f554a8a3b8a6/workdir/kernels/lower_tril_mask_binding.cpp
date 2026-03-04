#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void lower_tril_mask_launcher(float* C, cudaStream_t stream);

torch::Tensor lower_tril_mask(torch::Tensor C) {
    // Input validation
    TORCH_CHECK(C.is_cuda(), "Input C must be a CUDA tensor");
    TORCH_CHECK(C.is_contiguous(), "Input C must be contiguous");
    TORCH_CHECK(C.dtype() == torch::kFloat32, "Input C must be float32");
    TORCH_CHECK(C.dim() == 2, "Input must be 2D");

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    lower_tril_mask_launcher(
        C.data_ptr<float>(),
        stream
    );

    return C;
}

void register_lower_tril_mask(pybind11::module& m) {
    m.def("lower_tril_mask", &lower_tril_mask,
          "Lower triangular mask",
          py::arg("C"));
}

REGISTER_BINDING(lower_tril_mask, register_lower_tril_mask);
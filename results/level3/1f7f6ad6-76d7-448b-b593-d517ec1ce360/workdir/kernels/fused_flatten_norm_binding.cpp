#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_flatten_norm_launcher(float* output, const float* input);

torch::Tensor fused_flatten_norm_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.size(0) == 2048, "Input batch size must be 2048");
    TORCH_CHECK(input.size(1) == 512, "Input feature size must be 512");
    TORCH_CHECK(input.size(2) == 32, "Input cluster size must be 32");
    
    auto output = torch::empty({2048, 512 * 32}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_flatten_norm_launcher(output.data_ptr<float>(), input.data_ptr<float>());
    
    return output;
}

void register_fused_flatten_norm(pybind11::module& m) {
    m.def("fused_flatten_norm_forward", &fused_flatten_norm_forward,
          "Fused flatten and normalization forward",
          py::arg("input"));
}

REGISTER_BINDING(fused_flatten_norm, register_fused_flatten_norm);

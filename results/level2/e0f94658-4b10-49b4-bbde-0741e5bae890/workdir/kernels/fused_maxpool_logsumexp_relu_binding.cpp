
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_maxpool_logsumexp_relu_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor fused_maxpool_logsumexp_relu_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.size(0) == 4 && input.size(1) == 64 && input.size(2) == 32 && 
                input.size(3) == 128 && input.size(4) == 128, 
                "Input shape must be (4, 64, 32, 128, 128)");
    
    // Output shape: (4, 1, 16, 64, 64)
    auto output = torch::empty({4, 1, 16, 64, 64}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_maxpool_logsumexp_relu_launcher(output.data_ptr<float>(), input.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_maxpool_logsumexp_relu(pybind11::module& m) {
    m.def("fused_maxpool_logsumexp_relu_forward", &fused_maxpool_logsumexp_relu_forward,
          "Fused max pooling, log sum exp, and relu forward",
          py::arg("input"));
}

REGISTER_BINDING(fused_maxpool_logsumexp_relu, register_fused_maxpool_logsumexp_relu);

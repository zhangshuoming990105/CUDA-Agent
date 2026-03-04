
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_sigmoid_sum_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor fused_sigmoid_sum_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({128, 32768}), "Input must be (128, 32768)");
    
    // Create output tensor (shape: 128, 1)
    auto output = torch::empty({128, 1}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_sigmoid_sum_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_fused_sigmoid_sum(pybind11::module& m) {
    m.def("fused_sigmoid_sum_forward", &fused_sigmoid_sum_forward,
          "Fused sigmoid and sum forward",
          py::arg("input"));
}

REGISTER_BINDING(fused_sigmoid_sum, register_fused_sigmoid_sum);

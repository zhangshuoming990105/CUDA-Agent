#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void selu_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor selu_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.numel() == 4096LL * 393216LL, "Input must be of the expected size");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    selu_launcher(output.data_ptr<float>(), input.data_ptr<float>(), stream);
    
    return output;
}

void register_selu_kernel(pybind11::module& m) {
    m.def("selu_forward", &selu_forward, "SELU activation forward");
}

REGISTER_BINDING(selu_kernel, register_selu_kernel);
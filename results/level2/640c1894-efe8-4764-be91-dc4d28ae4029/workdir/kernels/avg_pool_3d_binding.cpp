// PyTorch binding for average pooling
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void avg_pool_3d_launcher(float* output, const float* input);

torch::Tensor avg_pool_3d_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({32, 32, 32, 64, 64}), "Input shape must be (32, 32, 32, 64, 64)");
    
    auto output = torch::empty({32, 32, 16, 32, 32}, input.options());
    
    avg_pool_3d_launcher(output.data_ptr<float>(), input.data_ptr<float>());
    
    return output;
}

void register_avg_pool_3d(pybind11::module& m) {
    m.def("avg_pool_3d_forward", &avg_pool_3d_forward, "Average Pool 3D Forward");
}

REGISTER_BINDING(avg_pool_3d, register_avg_pool_3d);
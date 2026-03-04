#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void max_pool_post_fused_launcher(float* output, const float* input, const float* subtract_param);

torch::Tensor max_pool_post_fused_forward(torch::Tensor input, torch::Tensor subtract_param) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kFloat32);
    TORCH_CHECK(subtract_param.is_cuda() && subtract_param.scalar_type() == torch::kFloat32);
    
    auto output = torch::empty({128, 16, 32, 32}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    max_pool_post_fused_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        subtract_param.data_ptr<float>()
    );
    
    return output;
}

void register_max_pool_post_fused(pybind11::module& m) {
    m.def("max_pool_post_fused_forward", &max_pool_post_fused_forward,
          "Fused max pool, softmax, subtract, swish, and max",
          py::arg("input"), py::arg("subtract_param"));
}

REGISTER_BINDING(max_pool_post_fused, register_max_pool_post_fused);

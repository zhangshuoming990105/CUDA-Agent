#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void avg_pool_3d_launcher(const float* input, float* output, cudaStream_t stream);

torch::Tensor avg_pool_3d_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty({16, 32, 64, 64, 128}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    avg_pool_3d_launcher(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_avg_pool_3d(pybind11::module& m) {
    m.def("avg_pool_3d_forward", &avg_pool_3d_forward,
          "3D Average Pooling forward",
          py::arg("input"));
}

REGISTER_BINDING(avg_pool_3d, register_avg_pool_3d);

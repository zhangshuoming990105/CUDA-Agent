#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void mean_reduction_launcher(const float* input, float* output, cudaStream_t stream);

torch::Tensor mean_reduction_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "Input must be float32");
    auto shape = input.sizes();
    TORCH_CHECK(shape.size() == 3, "Input must be 3D tensor");
    TORCH_CHECK(shape[0] == 128 && shape[1] == 4096 && shape[2] == 4095, 
               "Input must have shape (128, 4096, 4095)");
    
    // Output shape: (128, 4095)
    auto output = torch::empty({128, 4095}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    mean_reduction_launcher(input.data_ptr<float>(), output.data_ptr<float>(), stream);
    
    return output;
}

void register_mean_reduction(pybind11::module& m) {
    m.def("mean_reduction_forward", &mean_reduction_forward, 
          "Mean reduction forward along dim=1",
          py::arg("input"));
}

REGISTER_BINDING(mean_reduction, register_mean_reduction);

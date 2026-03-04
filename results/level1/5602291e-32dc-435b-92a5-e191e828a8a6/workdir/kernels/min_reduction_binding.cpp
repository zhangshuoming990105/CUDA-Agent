#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void min_reduction_launcher(const float* input, float* output);

torch::Tensor min_reduction_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 3, "Input must be 3D tensor");
    TORCH_CHECK(input.size(0) == 128, "Input batch size must be 128");
    TORCH_CHECK(input.size(1) == 4096, "Input dim1 must be 4096");
    TORCH_CHECK(input.size(2) == 4095, "Input dim2 must be 4095");
    
    // Output shape: (128, 4095)
    auto output = torch::empty({128, 4095}, input.options());
    
    min_reduction_launcher(input.data_ptr<float>(), output.data_ptr<float>());
    
    return output;
}

void register_min_reduction(pybind11::module& m) {
    m.def("min_reduction_forward", &min_reduction_forward, "Min reduction over dim1");
}

REGISTER_BINDING(min_reduction, register_min_reduction);

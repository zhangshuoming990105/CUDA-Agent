#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_scale_min_launcher(float* output, const float* input);

torch::Tensor fused_scale_min_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    // Output shape: (64, 1, 254, 254)
    auto output = torch::empty({64, 1, 254, 254}, input.options());
    
    fused_scale_min_launcher(output.data_ptr<float>(), input.data_ptr<float>());
    
    return output;
}

void register_fused_scale_min(pybind11::module& m) {
    m.def("fused_scale_min_forward", &fused_scale_min_forward, 
          "Fused scale and minimum operation",
          py::arg("input"));
}

REGISTER_BINDING(fused_scale_min, register_fused_scale_min);

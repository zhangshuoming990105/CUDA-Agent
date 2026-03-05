
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include "../binding_registry.h"

extern "C" void reverse_cumsum_launcher(float* output, const float* input);

torch::Tensor reverse_cumsum_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty_like(input);

    reverse_cumsum_launcher(output.data_ptr<float>(), input.data_ptr<float>());

    return output;
}

void register_reverse_cumsum(pybind11::module& m) {
    m.def("reverse_cumsum_forward", &reverse_cumsum_forward, 
          "Reverse cumulative sum forward");
}

REGISTER_BINDING(reverse_cumsum, register_reverse_cumsum);

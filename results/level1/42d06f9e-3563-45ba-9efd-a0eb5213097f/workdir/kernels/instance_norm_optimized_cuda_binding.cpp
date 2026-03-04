#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void instance_norm_optimized_launcher(const float* x, float* output);

torch::Tensor instance_norm_optimized_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.ndimension() == 4, "Input must be 4D tensor");

    auto output = torch::empty_like(x);

    instance_norm_optimized_launcher(x.data_ptr<float>(), output.data_ptr<float>());

    return output;
}

void register_instance_norm_optimized_cuda(pybind11::module& m) {
    m.def("instance_norm_optimized_forward", &instance_norm_optimized_forward, "Optimized InstanceNorm2D Forward");
}

REGISTER_BINDING(instance_norm_optimized_cuda, register_instance_norm_optimized_cuda);

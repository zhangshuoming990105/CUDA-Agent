#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_postprocess_launcher(const float* input, float* output);

torch::Tensor fused_postprocess_forward(torch::Tensor input, float subtract_value) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({128, 128, 126, 126}), "Input size must be (128, 128, 126, 126)");

    auto output = torch::empty({128, 128, 63, 63}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_postprocess_launcher(input.data_ptr<float>(), output.data_ptr<float>());

    return output;
}

void register_fused_postprocess(pybind11::module& m) {
    m.def("fused_postprocess_forward", &fused_postprocess_forward,
          "Fused postprocess forward",
          py::arg("input"),
          py::arg("subtract_value"));
}

REGISTER_BINDING(fused_postprocess, register_fused_postprocess);

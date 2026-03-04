#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_subtract_mish_launcher(float* output, const float* conv_out, float subtract1, float subtract2, int batch_size, int channels, int height, int width, cudaStream_t stream);

torch::Tensor fused_subtract_mish_forward(torch::Tensor conv_out, float subtract1, float subtract2) {
    TORCH_CHECK(conv_out.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(conv_out.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(conv_out.dtype() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty_like(conv_out);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    int batch_size = conv_out.size(0);
    int channels = conv_out.size(1);
    int height = conv_out.size(2);
    int width = conv_out.size(3);

    fused_subtract_mish_launcher(output.data_ptr<float>(), conv_out.data_ptr<float>(), subtract1, subtract2, batch_size, channels, height, width, stream);

    return output;
}

void register_fused_subtract_mish(pybind11::module& m) {
    m.def("fused_subtract_mish_forward", &fused_subtract_mish_forward, "Optimized fused two subtraction operations and mish activation", py::arg("conv_out"), py::arg("subtract1"), py::arg("subtract2"));
}

REGISTER_BINDING(fused_subtract_mish, register_fused_subtract_mish);

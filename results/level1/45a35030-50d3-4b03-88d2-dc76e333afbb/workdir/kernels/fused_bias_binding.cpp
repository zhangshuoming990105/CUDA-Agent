#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_launcher(float* output, const float* bias, 
                                    int batch_size, int channels, int depth, int height, int width);

torch::Tensor fused_bias_forward(torch::Tensor output, torch::Tensor bias,
                                 int batch_size, int channels, int depth, int height, int width) {
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == torch::kFloat32);
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat32 && bias.ndimension() == 1);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_bias_launcher(output.data_ptr<float>(), bias.data_ptr<float>(),
                       batch_size, channels, depth, height, width);
    
    return output;
}

void register_fused_bias(pybind11::module& m) {
    m.def("fused_bias_forward", &fused_bias_forward,
          "Fused Bias Forward",
          py::arg("output"), py::arg("bias"),
          py::arg("batch_size"), py::arg("channels"), py::arg("depth"),
          py::arg("height"), py::arg("width"));
}

REGISTER_BINDING(fused_bias, register_fused_bias);

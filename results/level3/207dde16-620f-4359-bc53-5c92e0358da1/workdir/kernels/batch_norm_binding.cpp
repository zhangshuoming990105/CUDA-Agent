#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void batch_norm_launcher(float* output, const float* input, const float* weight, const float* bias,
                                    const float* running_mean, const float* running_var, float eps, bool training,
                                    int batch_size, int channels, int height, int width, cudaStream_t stream);

torch::Tensor batch_norm_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  torch::Tensor running_mean, torch::Tensor running_var, float eps, bool training) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");

    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");

    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");

    TORCH_CHECK(running_mean.is_cuda(), "Running mean must be a CUDA tensor");
    TORCH_CHECK(running_mean.dtype() == torch::kFloat32, "Running mean must be float32");

    TORCH_CHECK(running_var.is_cuda(), "Running var must be a CUDA tensor");
    TORCH_CHECK(running_var.dtype() == torch::kFloat32, "Running var must be float32");

    TORCH_CHECK(input.dim() == 4, "Input must be 4D");

    auto output = torch::empty_like(input);

    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    batch_norm_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        training,
        batch_size,
        channels,
        height,
        width,
        stream
    );

    return output;
}

void register_batch_norm(pybind11::module& m) {
    m.def("batch_norm_forward", &batch_norm_forward, "BatchNorm Forward",
          py::arg("input"), py::arg("weight"), py::arg("bias"),
          py::arg("running_mean"), py::arg("running_var"),
          py::arg("eps"), py::arg("training"));
}

REGISTER_BINDING(batch_norm, register_batch_norm);

#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void correct_transposed_conv_launcher(float* output, const float* input, const float* weight);

torch::Tensor correct_transposed_conv_forward(torch::Tensor input, torch::Tensor weight) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");

    // Output shape: same as input for kernel_size=(3,7), stride=(1,1), padding=(1,3)
    auto output = torch::empty({8, 32, 512, 1024}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    correct_transposed_conv_launcher(output.data_ptr<float>(), input.data_ptr<float>(), weight.data_ptr<float>());
    
    return output;
}

void register_correct_transposed_conv(pybind11::module& m) {
    m.def("correct_transposed_conv_forward", &correct_transposed_conv_forward, 
          "Correct custom transposed convolution forward",
          py::arg("input"),
          py::arg("weight"));
}

REGISTER_BINDING(correct_transposed_conv, register_correct_transposed_conv);
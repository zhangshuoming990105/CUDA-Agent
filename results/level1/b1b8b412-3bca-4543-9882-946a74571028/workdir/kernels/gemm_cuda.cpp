#include <cuda_runtime.h>
#include <cublas_v2.h>


// C-interface for cuBLAS GEMM with TF32
extern "C" void gemm_cuda_launcher(
    float* C,
    const float* A,
    const float* B,
    int M, int K, int N,
    cudaStream_t stream) {

    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetStream(handle, stream);
    cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    // For row-major C = A * B
    // Convert to column-major operations: C^T = B^T * A^T
    cublasSgemm(
        handle,
        CUBLAS_OP_N,  // B^T in row-major is B in column-major
        CUBLAS_OP_N,  // A^T in row-major is A in column-major
        N,            // Columns of C^T
        M,            // Rows of C^T
        K,            // Columns of B^T and rows of A^T
        &alpha,
        B, N,         // B is (K, N) row-major = (N, K) column-major
        A, K,         // A is (M, K) row-major = (K, M) column-major
        &beta,
        C, N          // C is (M, N) row-major = (N, M) column-major
    );

    cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
    cublasDestroy(handle);
}

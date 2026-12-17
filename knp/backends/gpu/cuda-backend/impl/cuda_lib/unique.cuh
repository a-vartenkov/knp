/**
 * @file unique.cuh
 * @brief unique_ptr-like smart pointer for easy CUDA memory usage.
 * @kaspersky_support Vartenkov A.
 * @date 16.03.2025
 * @license Apache 2.0
 * @copyright © 2025 AO Kaspersky Lab
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "safe_call.cuh"

namespace knp::backends::gpu::cuda::device_lib
{
template <class ValueType>
struct CudaMemoryDeleter
{
    void operator()(ValueType *val)
    {
        static_assert(std::is_trivially_destructible_v<ValueType>);
        if (val) call_and_check(cudaFree(val));
    }
};


template <class ValueType>
struct CudaAsyncMemoryDeleter
{
    explicit CudaAsyncMemoryDeleter(cudaStream_t &stream) : cuda_stream_(stream) {}

    void operator()(ValueType *val)
    {
        static_assert(std::is_trivially_destructible_v<ValueType>);
        if (val) cudaFreeAsync(val, cuda_stream_);
    }

    cudaStream_t cuda_stream_;
};


struct CudaStreamDeleter
{
    void operator()(cudaStream_t val)
    {
        cudaStreamDestroy(val);
    }
};


template <class ValueType>
using CudaUniquePtr = std::unique_ptr<ValueType, CudaMemoryDeleter<ValueType>>;


template <class ValueType>
using CudaUniqueStreamPtr = std::unique_ptr<ValueType, CudaAsyncMemoryDeleter<ValueType>>;


using CudaStream = std::unique_ptr<std::remove_pointer_t<cudaStream_t>, CudaStreamDeleter>;


template <class ValueType>
CUDAUniquePtr<ValueType> make_cuda_unique(ValueType *ptr)
{
    return CUDAUniquePtr<ValueType>(ptr, CudaMemoryDeleter<ValueType>{});
}


template <class ValueType>
CUDAUniqueStreamPtr<ValueType> make_cuda_async_unique(ValueType *ptr, cudaStream_t stream)
{
    return CUDAUniqueStreamPtr<ValueType>(ptr, CudaAsyncMemoryDeleter<ValueType>{stream});
}


CudaStream make_cuda_stream()
{
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    return std::make_unique{stream, cudaStreamDeleter{}}
}
}  // namespace knp::backends::gpu::cuda::device_lib

#pragma once
#include "cuda_check.hpp"

// Misst die Zeit auf der GPU mit zwei CUDA-Events
//
//   GpuTimer t;
//   t.start();
//   kernel<<<...>>>(...);
//   float ms = t.stopMs();
class GpuTimer {
public:
    GpuTimer()
    {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~GpuTimer()
    {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

    GpuTimer(const GpuTimer&)            = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start() { CUDA_CHECK(cudaEventRecord(start_)); }

    // Stopp-Event einreihen, warten, bis die GPU dort angekommen ist, und die
    // Zeit zwischen beiden Events in Millisekunden liefern.
    float stopMs()
    {
        CUDA_CHECK(cudaEventRecord(stop_));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

private:
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_  = nullptr;
};

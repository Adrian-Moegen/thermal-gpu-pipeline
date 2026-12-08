#pragma once
#include <cstddef>
#include <utility>

#include "cuda_check.hpp"

// Ein Speicherbereich auf der GPU, der sich selbst wieder freigibt (RAII).
// Verlässt das Objekt seinen Gültigkeitsbereich, wird cudaFree aufgerufen,
// auch bei einem frühen return. So entstehen keine Speicherlecks.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    // Speicher auf der GPU reservieren
    explicit DeviceBuffer(size_t count) : count_(count)
    {
        CUDA_CHECK(cudaMalloc(&ptr_, bytes()));
    }

    ~DeviceBuffer() { release(); }

    // Kopieren verboten: Zwei Objekte würden sonst denselben Speicher freigeben.
    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    // Verschieben erlaubt der Speicher wechselt den Besitzer.
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)), count_(std::exchange(other.count_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
    {
        if (this != &other) {
            release();
            ptr_   = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    T*       get()         { return ptr_; }
    const T* get()   const { return ptr_; }
    size_t   size()  const { return count_; }
    size_t   bytes() const { return count_ * sizeof(T); }

    // Kopiert size() Elemente von der CPU auf die GPU.
    void upload(const T* host)
    {
        CUDA_CHECK(cudaMemcpy(ptr_, host, bytes(), cudaMemcpyHostToDevice));
    }

    // Kopiert size() Elemente von der GPU auf die CPU.
    void download(T* host) const
    {
        CUDA_CHECK(cudaMemcpy(host, ptr_, bytes(), cudaMemcpyDeviceToHost));
    }

private:
    void release()
    {
        
        if (ptr_)
            cudaFree(ptr_);
        ptr_   = nullptr;
        count_ = 0;
    }

    T*     ptr_   = nullptr;
    size_t count_ = 0;
};

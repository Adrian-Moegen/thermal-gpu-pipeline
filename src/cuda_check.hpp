#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Prüft den Rückgabewert eines CUDA-Aufrufs. Bei einem Fehler: Meldung mit
// Datei und Zeile ausgeben und das Programm beenden.

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",               \
                         cudaGetErrorString(err_), __FILE__, __LINE__);    \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

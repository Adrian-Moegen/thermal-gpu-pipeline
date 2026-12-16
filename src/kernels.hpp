#pragma once
#include <cstdint>

// namespace naive
namespace naive {

// Gauß 5x5
void gauss5x5(const uint16_t* d_in, uint16_t* d_out, const float* d_weights,
              int width, int height);

// Sobel 3x3
void sobel(const uint16_t* d_in, uint16_t* d_out, int width, int height);

// ABSICHTLICH FALSCH.
// Gleichzeitige Zugriffe auf denselben Bin gehen verloren, das Ergebnis ist zu klein
// und fällt bei jedem Lauf etwas anders aus. Setzt d_hist vorher auf 0.
void histogramRacy(const uint16_t* d_in, uint32_t* d_hist, int numPixels);

// Histogramm mit atomicAdd im Global Memory. d_hist: kHistBins Zähler.
// Setzt d_hist vorher auf 0 (cudaMemset).
void histogramGlobalAtomic(const uint16_t* d_in, uint32_t* d_hist, int numPixels);

// LUT anwenden: d_out[i] = d_lut[d_in[i] >> kHistShift]. d_lut: kHistBins Bytes.
void applyLut(const uint16_t* d_in, uint8_t* d_out, const uint8_t* d_lut, int numPixels);

}

// namespace optimized

namespace optimized {

    void init();

    void gaussSeparable(const uint16_t* d_in, float* d_tmp, uint16_t* d_out, int width, int height);

    void sobelTiled(const uint16_t* d_in, uint16_t* d_out, int width, int height);

    void histogramShared(const uint16_t* d_in, uint32_t* d_hist, int numPixels);

    void applyLutShared(const uint16_t* d_in, uint8_t* d_out, const uint8_t* d_lut, int numPixels);

}

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "image_io.hpp"

// CPU-Referenz der Pipeline: einfacher, gut lesbarer C++-Code ohne Optimierungen.
// Sie ist die "Wahrheit", gegen die alle GPU-Versionen geprüft werden.
// Ränder: überall Clamp-to-Edge (Koordinaten außerhalb -> nächster Randpixel).

// Gauß 5x5 mit Binomialgewichten (siehe pipeline_params.hpp).
Image16 cpuGauss5x5(const Image16& in);

// Sobel 3x3, Gradientenbetrag sqrt(gx^2 + gy^2) * kSobelScale.
Image16 cpuSobel(const Image16& in);

// Histogramm mit kHistBins Bins, Bin = Pixelwert >> kHistShift.
std::vector<uint32_t> cpuHistogram(const Image16& in);

// Aus dem Histogramm die Abbildung Bin -> 8-Bit-Wert berechnen (Histogrammausgleich).
// Auch die GPU-Pipeline nutzt diese Funktion: Die CDF hat nur 4096 Werte und wird
// auf der CPU berechnet.
std::vector<uint8_t> buildLut(const std::vector<uint32_t>& hist, size_t numPixels);

// LUT anwenden: out = lut[in >> kHistShift].
Image8 cpuApplyLut(const Image16& in, const std::vector<uint8_t>& lut);

// Histogrammausgleich komplett: Histogramm, LUT, Anwenden.
Image8 cpuEqualize(const Image16& in);

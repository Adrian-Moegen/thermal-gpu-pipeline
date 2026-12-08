#pragma once
#include <array>

// Gemeinsame Parameter der Pipeline. CPU-Referenz und GPU-Kernel binden diese
// Datei ein und rechnen damit garantiert mit denselben Werten.
//
// Hinweis für Device-Code: Skalare constexpr-Werte (kHistShift, kGaussRadius, ...)
// dürfen direkt in Kerneln stehen. Arrays wie kGauss1D dagegen nicht; nvcc meldet
// dann "identifier is undefined in device code". Die Gewichte kommen deshalb über
// einen Zeiger (naiv) bzw. später über __constant__-Speicher auf die GPU.

// Histogrammausgleich
inline constexpr int kHistShift = 4;                 // 16-Bit-Wert >> 4 = 12 Bit
inline constexpr int kHistBins  = 65536 >> kHistShift; // 4096 Bins

// Gauß 5x5
// Binomialgewichte 1-4-6-4-1 / 16: bekannte Näherung des Gauß-Filters mit sigma ~ 1.
// Der Nenner ist eine Zweierpotenz, alle Gewichte sind daher exakt als float darstellbar.
inline constexpr int   kGaussRadius = 2;
inline constexpr int   kGaussSize   = 2 * kGaussRadius + 1;   // 5
inline constexpr float kGauss1D[kGaussSize] = {1 / 16.f, 4 / 16.f, 6 / 16.f, 4 / 16.f, 1 / 16.f};

// 2D-Gewichte als äußeres Produkt der 1D-Gewichte, zeilenweise (Index dy * 5 + dx).
// Summe aller Gewichte: 1.
inline std::array<float, kGaussSize * kGaussSize> gaussWeights2D()
{
    std::array<float, kGaussSize * kGaussSize> w{};
    for (int i = 0; i < kGaussSize; ++i)
        for (int j = 0; j < kGaussSize; ++j)
            w[i * kGaussSize + j] = kGauss1D[i] * kGauss1D[j];
    return w;
}

// Sobel
// Größter Gradientenbetrag: 4 * 65535 * sqrt(2) ~ 370.000. Geteilt durch 8 bleiben
// höchstens ~46.341, das passt ohne Abschneiden in 16 Bit.
inline constexpr float kSobelScale = 1.0f / 8.0f;

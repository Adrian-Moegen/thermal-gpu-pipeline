#include "cpu_reference.hpp"

#include <algorithm>
#include <cmath>

#include "pipeline_params.hpp"

namespace {

int clampi(int v, int lo, int hi) { return std::min(std::max(v, lo), hi); }

// float -> uint16 mit Rundung. Werte sind hier nie negativ, daher reicht +0.5.
uint16_t toU16(float v) { return static_cast<uint16_t>(std::min(v + 0.5f, 65535.0f)); }

Image16 makeLike(const Image16& in)
{
    Image16 out;
    out.width  = in.width;
    out.height = in.height;
    out.data.resize(in.data.size());
    return out;
}

} // namespace

Image16 cpuGauss5x5(const Image16& in)
{
    Image16 out = makeLike(in);
    const auto w = gaussWeights2D();

    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            // Reihenfolge: dy außen, dx innen. Der naive GPU-Kernel summiert genauso.
            float sum = 0.0f;
            for (int dy = -kGaussRadius; dy <= kGaussRadius; ++dy) {
                const int yy = clampi(y + dy, 0, in.height - 1);
                for (int dx = -kGaussRadius; dx <= kGaussRadius; ++dx) {
                    const int xx = clampi(x + dx, 0, in.width - 1);
                    sum += w[(dy + kGaussRadius) * kGaussSize + (dx + kGaussRadius)] *
                           static_cast<float>(in.at(xx, yy));
                }
            }
            out.at(x, y) = toU16(sum);
        }
    }
    return out;
}

Image16 cpuSobel(const Image16& in)
{
    Image16 out = makeLike(in);

    for (int y = 0; y < in.height; ++y) {
        const int ym = clampi(y - 1, 0, in.height - 1);
        const int yp = clampi(y + 1, 0, in.height - 1);
        for (int x = 0; x < in.width; ++x) {
            const int xm = clampi(x - 1, 0, in.width - 1);
            const int xp = clampi(x + 1, 0, in.width - 1);

            auto p = [&](int xx, int yy) { return static_cast<int>(in.at(xx, yy)); };

            // Gx: rechte Spalte minus linke Spalte, Gy: untere Zeile minus obere Zeile,
            // jeweils mit Gewichten 1-2-1. Betrag höchstens 4 * 65535 = 262.140, passt in int.
            const int gx = (p(xp, ym) + 2 * p(xp, y) + p(xp, yp)) -
                           (p(xm, ym) + 2 * p(xm, y) + p(xm, yp));
            const int gy = (p(xm, yp) + 2 * p(x, yp) + p(xp, yp)) -
                           (p(xm, ym) + 2 * p(x, ym) + p(xp, ym));

            // Quadrieren in float: gx * gx als int würde überlaufen (262.140^2 ~ 6,9e10).
            const float fx = static_cast<float>(gx);
            const float fy = static_cast<float>(gy);
            out.at(x, y) = toU16(std::sqrt(fx * fx + fy * fy) * kSobelScale);
        }
    }
    return out;
}

std::vector<uint32_t> cpuHistogram(const Image16& in)
{
    std::vector<uint32_t> hist(kHistBins, 0);
    for (const uint16_t v : in.data)
        ++hist[v >> kHistShift];
    return hist;
}

std::vector<uint8_t> buildLut(const std::vector<uint32_t>& hist, size_t numPixels)
{
    std::vector<uint8_t> lut(kHistBins, 0);

    // cdfMin: Anzahl der Pixel im ersten belegten Bin. Dieser Bin wird auf 0 abgebildet.
    uint64_t cdfMin = 0;
    for (const uint32_t h : hist) {
        if (h != 0) {
            cdfMin = h;
            break;
        }
    }

    // Konstantes (oder leeres) Bild: alle Pixel in einem Bin. Es gibt nichts zu
    // spreizen, und die Formel unten würde durch 0 teilen.
    if (numPixels <= cdfMin)
        return lut;

    // Klassische Formel: lut = round((cdf - cdfMin) / (N - cdfMin) * 255).
    // Damit landet der erste belegte Bin auf 0 und der letzte auf 255.
    const double scale = 255.0 / static_cast<double>(numPixels - cdfMin);
    uint64_t cdf = 0;
    for (int b = 0; b < kHistBins; ++b) {
        cdf += hist[b];
        if (cdf < cdfMin)
            continue;   // leere Bins vor dem ersten belegten: bleiben 0
        lut[b] = static_cast<uint8_t>(std::lround(static_cast<double>(cdf - cdfMin) * scale));
    }
    return lut;
}

Image8 cpuApplyLut(const Image16& in, const std::vector<uint8_t>& lut)
{
    Image8 out;
    out.width  = in.width;
    out.height = in.height;
    out.data.resize(in.data.size());
    for (size_t i = 0; i < in.data.size(); ++i)
        out.data[i] = lut[in.data[i] >> kHistShift];
    return out;
}

Image8 cpuEqualize(const Image16& in)
{
    return cpuApplyLut(in, buildLut(cpuHistogram(in), in.data.size()));
}

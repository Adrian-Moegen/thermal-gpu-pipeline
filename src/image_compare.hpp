#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>

// Pixelweiser Vergleich zweier gleich großer Bilder (Image16 oder Image8).
// Genutzt von verify (harte Prüfung) und run (Statistik).

struct CompareResult {
    int    maxDiff = 0;   // größte Abweichung in Graustufen
    size_t numDiff = 0;   // Anzahl Pixel mit Abweichung > 0
    size_t total   = 0;   // Anzahl Pixel insgesamt
    int    firstX  = -1;  // erste abweichende Position (zum Debuggen)
    int    firstY  = -1;

    double percentDiff() const { return total ? 100.0 * numDiff / total : 0.0; }
};

template <typename Img>
CompareResult compareImages(const Img& a, const Img& b)
{
    CompareResult r;
    r.total = a.data.size();
    for (int y = 0; y < a.height; ++y) {
        for (int x = 0; x < a.width; ++x) {
            const int d = std::abs(static_cast<int>(a.at(x, y)) - static_cast<int>(b.at(x, y)));
            if (d == 0)
                continue;
            if (r.numDiff == 0) {
                r.firstX = x;
                r.firstY = y;
            }
            ++r.numDiff;
            r.maxDiff = std::max(r.maxDiff, d);
        }
    }
    return r;
}

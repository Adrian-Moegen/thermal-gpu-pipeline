#include "test_image.hpp"

#include <algorithm>
#include <random>

Image16 makeTestImage(int width, int height, unsigned seed)
{
    Image16 img;
    img.width  = width;
    img.height = height;
    img.data.resize(static_cast<size_t>(width) * height);

    // Lage und Größe relativ zum Bild, damit es auch bei anderen Auflösungen passt.
    struct Circle { float cx, cy, r, value; };
    const float s = static_cast<float>(std::min(width, height));
    const Circle objects[] = {
        { 0.25f * width, 0.35f * height, 0.12f * s, 50000.0f },
        { 0.60f * width, 0.60f * height, 0.16f * s, 52000.0f },
        { 0.82f * width, 0.25f * height, 0.08f * s, 48000.0f },
    };

    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, 1500.0f);

    const float xMax = static_cast<float>(std::max(width - 1, 1));

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float v = 20000.0f + 10000.0f * (x / xMax);

            for (const Circle& c : objects) {
                const float dx = x - c.cx;
                const float dy = y - c.cy;
                if (dx * dx + dy * dy <= c.r * c.r)
                    v = c.value;
            }

            v += noise(rng);
            v = std::clamp(v, 0.0f, 65535.0f);
            img.at(x, y) = static_cast<uint16_t>(v + 0.5f);   // runden
        }
    }
    return img;
}

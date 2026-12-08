#pragma once
#include "image_io.hpp"

// Erzeugt ein synthetisches Wärmebild, an dem jede Pipeline-Stufe etwas zu tun hat:
//  - Hintergrund: Verlauf von links (20.000) nach rechts (30.000), kühle Umgebung
//  - drei warme Objekte: Kreise um 50.000 mit harten Kanten (für Sobel)
//  - Sensorrauschen: normalverteilt, Standardabweichung 1500 (für den Gauß-Filter)
// Gleicher seed ergibt bei jedem Lauf dasselbe Bild.
Image16 makeTestImage(int width, int height, unsigned seed = 42);

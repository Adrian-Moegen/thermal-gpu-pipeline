#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct Image16 {
    int width  = 0;
    int height = 0;
    std::vector<uint16_t> data;   // width * height Werte, Zeile für Zeile

    uint16_t& at(int x, int y)       { return data[y * width + x]; }
    uint16_t  at(int x, int y) const { return data[y * width + x]; }
};

// 8-Bit-Bild, z. B. das Anzeigebild nach dem Histogrammausgleich.
struct Image8 {
    int width  = 0;
    int height = 0;
    std::vector<uint8_t> data;    // width * height Werte, Zeile für Zeile

    uint8_t& at(int x, int y)       { return data[y * width + x]; }
    uint8_t  at(int x, int y) const { return data[y * width + x]; }
};

// Schreibt ein 16-Bit-PGM (P5, maxval 65535). false, wenn das Schreiben fehlschlägt.
bool writePGM16(const std::string& path, const Image16& img);

// Schreibt ein 8-Bit-PGM (P5, maxval 255, 1 Byte pro Wert).
bool writePGM8(const std::string& path, const Image8& img);

// Liest ein 16-Bit-PGM. false bei fehlender Datei oder falschem Format.
bool readPGM16(const std::string& path, Image16& img);
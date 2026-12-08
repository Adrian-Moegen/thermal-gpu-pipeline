#include "image_io.hpp"

#include <cctype>
#include <fstream>
#include <limits>
#include <utility>

// PGM-Format (Netpbm, binär "P5"):
//   P5 <Breite> <Höhe> <maxval> <genau ein Whitespace> <Rohdaten>
// Bei maxval > 255 belegt jeder Wert 2 Bytes, höherwertiges Byte zuerst (big-endian).
// Im Header dürfen Kommentare stehen: '#' bis Zeilenende.

namespace {

// Überspringt Whitespace und Kommentare im Header.
void skipWhitespaceAndComments(std::istream& in)
{
    for (;;) {
        const int c = in.peek();
        if (c == '#')
            in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        else if (c != EOF && std::isspace(c))
            in.get();
        else
            return;
    }
}

bool readHeaderNumber(std::istream& in, int& value)
{
    skipWhitespaceAndComments(in);
    in >> value;
    return static_cast<bool>(in);
}

} // namespace

bool writePGM16(const std::string& path, const Image16& img)
{
    if (img.width <= 0 || img.height <= 0 ||
        img.data.size() != static_cast<size_t>(img.width) * img.height)
        return false;

    std::ofstream out(path, std::ios::binary);
    if (!out)
        return false;

    out << "P5\n" << img.width << ' ' << img.height << "\n65535\n";

    // In Big-Endian-Bytes umwandeln und in einem Rutsch schreiben.
    std::vector<unsigned char> bytes(img.data.size() * 2);
    for (size_t i = 0; i < img.data.size(); ++i) {
        bytes[2 * i]     = static_cast<unsigned char>(img.data[i] >> 8);
        bytes[2 * i + 1] = static_cast<unsigned char>(img.data[i] & 0xFF);
    }
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(out);
}

bool writePGM8(const std::string& path, const Image8& img)
{
    if (img.width <= 0 || img.height <= 0 ||
        img.data.size() != static_cast<size_t>(img.width) * img.height)
        return false;

    std::ofstream out(path, std::ios::binary);
    if (!out)
        return false;

    // Bei maxval <= 255 belegt jeder Wert genau 1 Byte, die Byte-Reihenfolge spielt keine Rolle.
    out << "P5\n" << img.width << ' ' << img.height << "\n255\n";
    out.write(reinterpret_cast<const char*>(img.data.data()),
              static_cast<std::streamsize>(img.data.size()));
    return static_cast<bool>(out);
}

bool readPGM16(const std::string& path, Image16& img)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return false;

    char magic[2] = {};
    if (!in.read(magic, 2) || magic[0] != 'P' || magic[1] != '5')
        return false;

    int width = 0, height = 0, maxval = 0;
    if (!readHeaderNumber(in, width) ||
        !readHeaderNumber(in, height) ||
        !readHeaderNumber(in, maxval))
        return false;

    // Nur 16-Bit-PGMs (2 Bytes pro Wert) werden akzeptiert.
    if (width <= 0 || height <= 0 || maxval < 256 || maxval > 65535)
        return false;

    // Nach maxval kommt genau ein Whitespace-Zeichen, danach die Rohdaten.
    const int sep = in.get();
    if (sep == EOF || !std::isspace(sep))
        return false;

    const size_t count = static_cast<size_t>(width) * height;
    std::vector<unsigned char> bytes(count * 2);
    in.read(reinterpret_cast<char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
    if (static_cast<size_t>(in.gcount()) != bytes.size())
        return false;   // Datei zu kurz

    // Erst bei Erfolg das Ergebnis übernehmen, damit img bei Fehlern unverändert bleibt.
    Image16 result;
    result.width  = width;
    result.height = height;
    result.data.resize(count);
    for (size_t i = 0; i < count; ++i)
        result.data[i] = static_cast<uint16_t>((bytes[2 * i] << 8) | bytes[2 * i + 1]);

    img = std::move(result);
    return true;
}

#pragma once
#include <map>
#include <string>
#include <string_view>

struct IniError {
    int line = 0;            // 1-based line of the first error
    std::string message;     // free text
};
using IniData = std::map<std::string, std::map<std::string, std::string>>;

// Parses text into out (out is cleared first). Returns true on success; on the
// first error fills err and returns false (out is then unspecified).
bool parse_ini(std::string_view text, IniData& out, IniError& err);

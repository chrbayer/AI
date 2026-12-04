#include "ini.hpp"

namespace {
bool ws(char c) { return c == ' ' || c == '\t'; }
std::string_view trim(std::string_view s) {
    while (!s.empty() && ws(s.front())) s.remove_prefix(1);
    while (!s.empty() && ws(s.back())) s.remove_suffix(1);
    return s;
}
bool only_comment(std::string_view rest) {
    rest = trim(rest);
    return rest.empty() || rest.front() == ';' || rest.front() == '#';
}
bool fail(IniError& err, int line, const char* msg) {
    err.line = line;
    err.message = msg;
    return false;
}
}  // namespace

bool parse_ini(std::string_view text, IniData& out, IniError& err) {
    out.clear();
    std::string section;
    out[section];
    int lineno = 0;
    std::size_t pos = 0;
    while (pos <= text.size()) {
        std::size_t nl = text.find('\n', pos);
        if (nl == std::string_view::npos) nl = text.size();
        std::string_view line = text.substr(pos, nl - pos);
        pos = nl + 1;
        ++lineno;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        std::string_view t = trim(line);
        if (t.empty() || t.front() == ';' || t.front() == '#') {
            if (nl == text.size()) break;
            continue;
        }
        if (t.front() == '[') {
            std::size_t close = t.find(']');
            if (close == std::string_view::npos) return fail(err, lineno, "missing ]");
            std::string_view name = trim(t.substr(1, close - 1));
            if (name.empty()) return fail(err, lineno, "empty section name");
            if (!only_comment(t.substr(close + 1))) return fail(err, lineno, "text after section header");
            section.assign(name);
            out[section];
        } else {
            std::size_t eq = t.find('=');
            if (eq == std::string_view::npos) return fail(err, lineno, "expected key = value");
            std::string key(trim(t.substr(0, eq)));
            if (key.empty()) return fail(err, lineno, "empty key");
            std::string_view v = trim(t.substr(eq + 1));
            std::string value;
            if (!v.empty() && v.front() == '"') {
                std::size_t i = 1;
                bool closed = false;
                for (; i < v.size(); ++i) {
                    char c = v[i];
                    if (c == '"') { closed = true; break; }
                    if (c == '\\') {
                        if (++i >= v.size()) break;
                        switch (v[i]) {
                            case '"': value += '"'; break;
                            case '\\': value += '\\'; break;
                            case 'n': value += '\n'; break;
                            case 't': value += '\t'; break;
                            default: return fail(err, lineno, "bad escape");
                        }
                    } else {
                        value += c;
                    }
                }
                if (!closed) return fail(err, lineno, "unterminated string");
                if (!only_comment(v.substr(i + 1))) return fail(err, lineno, "text after string");
            } else {
                std::string_view raw = t.substr(eq + 1);
                std::size_t cut = raw.size();
                for (std::size_t i = 1; i < raw.size(); ++i)
                    if ((raw[i] == ';' || raw[i] == '#') && ws(raw[i - 1])) { cut = i; break; }
                value.assign(trim(raw.substr(0, cut)));
            }
            auto& sec = out[section];
            if (!sec.emplace(std::move(key), std::move(value)).second) return fail(err, lineno, "duplicate key");
        }
        if (nl == text.size()) break;
    }
    if (out[""].empty()) out.erase("");
    return true;
}

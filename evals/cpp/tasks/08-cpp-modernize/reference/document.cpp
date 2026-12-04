#include "document.hpp"
#include <cctype>
#include <utility>

Document::Document(const char* title) : title_(title) {}

Document::Document(Document&& other) noexcept
    : title_(std::exchange(other.title_, {})), paras_(std::exchange(other.paras_, {})) {}

Document& Document::operator=(Document&& other) noexcept {
    if (this != &other) {
        title_ = std::exchange(other.title_, {});
        paras_ = std::exchange(other.paras_, {});
    }
    return *this;
}

const char* Document::title() const { return title_.c_str(); }
void Document::set_title(const char* title) { title_ = title; }
void Document::add_paragraph(const char* text) { paras_.emplace_back(text); }
std::size_t Document::size() const { return paras_.size(); }

const char* Document::paragraph(std::size_t i) const {
    return i < paras_.size() ? paras_[i].c_str() : nullptr;
}

long Document::find(const char* needle) const {
    for (std::size_t i = 0; i < paras_.size(); ++i)
        if (paras_[i].find(needle) != std::string::npos) return static_cast<long>(i);
    return -1;
}

bool Document::remove(std::size_t i) {
    if (i >= paras_.size()) return false;
    paras_.erase(paras_.begin() + static_cast<std::ptrdiff_t>(i));
    return true;
}

std::size_t Document::word_count() const {
    std::size_t words = 0;
    for (const auto& p : paras_) {
        bool in_word = false;
        for (unsigned char c : p) {
            if (std::isspace(c)) in_word = false;
            else if (!in_word) { in_word = true; ++words; }
        }
    }
    return words;
}

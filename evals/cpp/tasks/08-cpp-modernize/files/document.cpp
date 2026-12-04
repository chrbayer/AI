#include "document.hpp"
#include <cctype>
#include <cstdlib>
#include <cstring>

Document::Document(const char* title) : count_(0), cap_(4) {
    title_ = new char[strlen(title) + 1];
    strcpy(title_, title);
    paras_ = (char**)malloc(cap_ * sizeof(char*));
}

Document::~Document() {
    delete title_;
    for (std::size_t i = 0; i < count_; i++) delete[] paras_[i];
    free(paras_);
}

const char* Document::title() const { return title_; }

void Document::set_title(const char* title) {
    delete[] title_;
    title_ = new char[strlen(title) + 1];
    strcpy(title_, title);
}

void Document::add_paragraph(const char* text) {
    if (count_ == cap_) {
        cap_ *= 2;
        paras_ = (char**)realloc(paras_, cap_ * sizeof(char*));
    }
    paras_[count_] = new char[strlen(text) + 1];
    strcpy(paras_[count_], text);
    count_++;
}

std::size_t Document::size() const { return count_; }

const char* Document::paragraph(std::size_t i) const {
    if (i > count_) return nullptr;
    return paras_[i];
}

long Document::find(const char* needle) const {
    for (std::size_t i = 0; i < count_; i++)
        if (strstr(paras_[i], needle)) return (long)i;
    return -1;
}

bool Document::remove(std::size_t i) {
    if (i >= count_) return false;
    delete[] paras_[i];
    for (std::size_t k = i; k + 1 < count_; k++) paras_[k] = paras_[k + 1];
    count_--;
    return true;
}

std::size_t Document::word_count() const {
    std::size_t words = 0;
    for (std::size_t i = 0; i < count_; i++) {
        bool in_word = false;
        for (const char* p = paras_[i]; *p; p++) {
            if (isspace(*p)) in_word = false;
            else if (!in_word) { in_word = true; words++; }
        }
    }
    return words;
}

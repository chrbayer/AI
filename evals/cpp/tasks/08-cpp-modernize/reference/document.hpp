#ifndef DOCUMENT_HPP
#define DOCUMENT_HPP
#include <cstddef>
#include <string>
#include <vector>

class Document {
public:
    explicit Document(const char* title);
    ~Document() = default;
    Document(const Document&) = default;
    Document& operator=(const Document&) = default;
    Document(Document&& other) noexcept;
    Document& operator=(Document&& other) noexcept;

    const char* title() const;
    void set_title(const char* title);

    void add_paragraph(const char* text);
    std::size_t size() const;
    const char* paragraph(std::size_t i) const;
    long find(const char* needle) const;        // index of the first paragraph containing needle, or -1
    bool remove(std::size_t i);
    std::size_t word_count() const;             // words: maximal runs of non-space characters

private:
    std::string title_;
    std::vector<std::string> paras_;
};

#endif

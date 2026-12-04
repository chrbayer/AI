#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include "check.h"
#include "document.hpp"

static_assert(std::is_nothrow_move_constructible_v<Document>, "move ctor must be noexcept");
static_assert(std::is_nothrow_move_assignable_v<Document>, "move assignment must be noexcept");
static_assert(std::is_copy_constructible_v<Document> && std::is_copy_assignable_v<Document>);

static void t_basic(void) {
    Document d("Title");
    CHECK(std::strcmp(d.title(), "Title") == 0);
    d.add_paragraph("first paragraph");
    d.add_paragraph("second one here");
    CHECK(d.size() == 2);
    CHECK(std::strcmp(d.paragraph(1), "second one here") == 0);
    CHECK(d.paragraph(2) == nullptr);
    CHECK(d.paragraph(1000) == nullptr);
    d.set_title("New");
    CHECK(std::strcmp(d.title(), "New") == 0);
}
static void t_many(void) {
    Document d("t");
    for (int i = 0; i < 1000; i++) d.add_paragraph(("p" + std::to_string(i)).c_str());
    CHECK(d.size() == 1000);
    CHECK(std::strcmp(d.paragraph(999), "p999") == 0);
    CHECK(d.find("p500") == 500);
    CHECK(d.find("zzz") == -1);
}
static void t_remove(void) {
    Document d("t");
    d.add_paragraph("a"); d.add_paragraph("b"); d.add_paragraph("c");
    CHECK(d.remove(1));
    CHECK(d.size() == 2 && std::strcmp(d.paragraph(1), "c") == 0);
    CHECK(!d.remove(2));
    CHECK(d.size() == 2);
    CHECK(d.remove(0) && d.remove(0) && d.size() == 0);
    CHECK(!d.remove(0));
}
static void t_copy(void) {
    Document a("A");
    a.add_paragraph("x");
    Document b(a);
    b.add_paragraph("y");
    b.set_title("B");
    CHECK(a.size() == 1 && b.size() == 2);
    CHECK(std::strcmp(a.title(), "A") == 0 && std::strcmp(b.title(), "B") == 0);
    Document c("C");
    c.add_paragraph("c1");
    c = a;
    CHECK(c.size() == 1 && std::strcmp(c.paragraph(0), "x") == 0 && std::strcmp(c.title(), "A") == 0);
    a.add_paragraph("only a");
    CHECK(c.size() == 1);
}
static void t_move(void) {
    Document a("A");
    a.add_paragraph("x");
    Document b(std::move(a));
    CHECK(b.size() == 1 && std::strcmp(b.title(), "A") == 0);
    CHECK(a.size() == 0 && std::strcmp(a.title(), "") == 0);
    a.add_paragraph("reused");
    CHECK(a.size() == 1);
    Document c("C");
    c = std::move(b);
    CHECK(c.size() == 1 && std::strcmp(c.title(), "A") == 0);
    CHECK(b.size() == 0 && std::strcmp(b.title(), "") == 0);
}
static void t_self_assign(void) {
    Document a("A");
    a.add_paragraph("x");
    Document& r = a;
    a = r;
    CHECK(a.size() == 1 && std::strcmp(a.title(), "A") == 0);
    a = std::move(r);
    CHECK(a.size() == 1 && std::strcmp(a.title(), "A") == 0 && std::strcmp(a.paragraph(0), "x") == 0);
}
static void t_word_count(void) {
    Document d("t");
    d.add_paragraph("  hello   world ");
    d.add_paragraph("one\ttwo\nthree");
    d.add_paragraph("");
    d.add_paragraph("caf\xC3\xA9 na\xC3\xAFve \xE2\x80\x94 ok");   /* UTF-8 bytes >= 0x80 */
    CHECK(d.word_count() == 9);
}
static void t_pointer_stability(void) {
    Document d("t");
    d.add_paragraph("keep");
    const char* p = d.paragraph(0);
    const Document& cd = d;
    CHECK(cd.find("ee") == 0);
    CHECK(std::strcmp(p, "keep") == 0);
}

int main() {
    static const struct test_case T[] = {
        TEST(t_basic), TEST(t_many), TEST(t_remove), TEST(t_copy), TEST(t_move), TEST(t_self_assign),
        TEST(t_word_count), TEST(t_pointer_stability)};
    RUN(T);
}

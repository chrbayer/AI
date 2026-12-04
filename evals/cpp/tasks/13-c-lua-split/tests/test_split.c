#include <string.h>
#include "check.h"
#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"

static void run(const char *code) {
    lua_State *L = luaL_newstate();
    REQUIRE(L);
    luaL_openlibs(L);
    int rc = luaL_loadstring(L, code);
    if (rc == LUA_OK) rc = lua_pcall(L, 0, 0, 0);
    if (rc != LUA_OK) fprintf(stderr, "  lua: %s\n", lua_tostring(L, -1));
    CHECK(rc == LUA_OK);
    lua_close(L);
}

#define LUA(name, code) static void name(void) { run(code); }

static const char *prelude =
    "function eq(t, u) if #t ~= #u then return false end "
    "for i = 1, #t do if t[i] ~= u[i] then return false end end "
    "for k in pairs(t) do if math.type(k) ~= 'integer' or k < 1 or k > #t then return false end end return true end\n"
    "function fails(f, ...) local ok, err = pcall(f, ...) return not ok and type(err) == 'string', err end\n";

static void runp(const char *code) {
    char buf[8192];
    snprintf(buf, sizeof buf, "%s%s", prelude, code);
    run(buf);
}
#define LUAP(name, code) static void name(void) { runp(code); }

LUAP(t_basic, "assert(eq(string.split('a,b,c', ','), {'a','b','c'}))")
LUAP(t_method, "assert(eq(('x y'):split(' '), {'x','y'}))")
LUAP(t_empty_pieces, "assert(eq(('a,,b'):split(','), {'a','','b'})) assert(eq((',a,'):split(','), {'','a',''}))")
LUAP(t_empty_string, "assert(eq((''):split(','), {''}))")
LUAP(t_no_sep_found, "assert(eq(('abc'):split(';'), {'abc'}))")
LUAP(t_multichar_sep, "assert(eq(('a::b::::c'):split('::'), {'a','b','','c'}))")
LUAP(t_no_overlap, "assert(eq(('aaaa'):split('aa'), {'','',''})) assert(eq(('aaa'):split('aa'), {'','a'}))")
LUAP(t_plain_not_pattern, "assert(eq(('a.b%c'):split('.'), {'a','b%c'})) assert(eq(('1%d2%d'):split('%d'), {'1','2',''}))")
LUAP(t_maxsplit,
     "assert(eq(('a,b,c,d'):split(',', 2), {'a','b','c,d'}))"
     "assert(eq(('a,b'):split(',', 0), {'a,b'}))"
     "assert(eq(('a,b'):split(',', 5), {'a','b'}))"
     "assert(eq(('a,b'):split(',', nil), {'a','b'}))"
     "assert(eq(('a,b,c'):split(',', 1.0), {'a','b,c'}))")
LUAP(t_errors,
     "assert(fails(string.split, 'abc', ''))"
     "assert(fails(string.split, 'abc', ',', -1))"
     "assert(fails(string.split, 'abc', ',', 1.5))"
     "assert(fails(string.split, 'abc', ',', 'x'))"
     "assert(fails(string.split, nil, ','))"
     "assert(fails(string.split, 'abc'))"
     "local ok, err = fails(string.split, 'abc', '') assert(err:find('bad argument #2', 1, true), err)")
LUAP(t_numbers, "assert(eq(string.split(12312, 2), {'1','31',''})) assert(eq(('3.5'):split(5), {'3.',''}))")
LUAP(t_binary, "assert(eq(('a\\0b\\0\\0c'):split('\\0'), {'a','b','','c'})) assert(eq(('x\\0y'):split(','), {'x\\0y'}))")
LUAP(t_large,
     "local parts = {} for i = 1, 20000 do parts[i] = tostring(i) end "
     "local t = table.concat(parts, '<>'):split('<>') "
     "assert(#t == 20000 and t[1] == '1' and t[20000] == '20000' and t[777] == '777')")
LUAP(t_strip_default,
     "assert(('  hi  '):strip() == 'hi') assert(('\\t\\n x y \\r\\v\\f'):strip() == 'x y')"
     "assert((''):strip() == '') assert(('   '):strip() == '') assert(('abc'):strip() == 'abc')")
LUAP(t_strip_chars,
     "assert(('xxhixyx'):strip('xy') == 'hi') assert(('--a-b--'):strip('-') == 'a-b')"
     "assert(('  hi  '):strip('') == '  hi  ') assert(('aaa'):strip('a') == '')"
     "assert(string.strip('%%a.%%', '%.') == 'a')")
LUAP(t_strip_binary,
     "assert(('\\0\\0ab\\0'):strip('\\0') == 'ab') assert(('\\255x\\255'):strip('\\255') == 'x')"
     "assert(('\\0 a \\0'):strip() == '\\0 a \\0')")
LUAP(t_strip_errors, "assert(fails(string.strip)) assert(fails(string.strip, {}))")
LUAP(t_strip_number, "assert(string.strip(1001, '1') == '00')")
LUAP(t_existing_functions,
     "assert(('abc'):upper() == 'ABC') assert(('hello'):find('l') == 3)"
     "assert(string.format('%5.2f', 3.14159) == ' 3.14') assert(('x'):rep(3, ',') == 'x,x,x')"
     "assert(select('#', string.unpack('i4i4', string.pack('i4i4', 1, 2))) == 3)")

int main(void) {
    static const struct test_case T[] = {
        TEST(t_basic), TEST(t_method), TEST(t_empty_pieces), TEST(t_empty_string), TEST(t_no_sep_found),
        TEST(t_multichar_sep), TEST(t_no_overlap), TEST(t_plain_not_pattern), TEST(t_maxsplit), TEST(t_errors),
        TEST(t_numbers), TEST(t_binary), TEST(t_large), TEST(t_strip_default), TEST(t_strip_chars),
        TEST(t_strip_binary), TEST(t_strip_errors), TEST(t_strip_number), TEST(t_existing_functions)};
    RUN(T);
}

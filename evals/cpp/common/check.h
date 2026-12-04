/* Minimal test runner shared by every task (C and C++). Each test runs in its own
 * forked process, so a crash or a sanitizer abort fails that test only; the
 * runner prints "PASS name" / "FAIL name" per test and "RESULT passed/total".
 *
 *   static void t_basic(void) { CHECK(f(1) == 2); }
 *   int main(void) { static const struct test_case T[] = { TEST(t_basic) }; RUN(T); }
 */
#ifndef EVAL_CHECK_H
#define EVAL_CHECK_H
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

struct test_case { const char *name; void (*fn)(void); };
#define TEST(f) { #f, f }

static int check_failed_ = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "  check failed %s:%d: %s\n", __FILE__, __LINE__, #c); \
                                  check_failed_ = 1; } } while (0)
#define REQUIRE(c) do { if (!(c)) { fprintf(stderr, "  required %s:%d: %s\n", __FILE__, __LINE__, #c); \
                                    exit(1); } } while (0)

#ifndef CHECK_TIMEOUT
#define CHECK_TIMEOUT 30
#endif

static int run_tests_(const struct test_case *t, int n) {
    int passed = 0;
    for (int i = 0; i < n; i++) {
        fflush(stdout); fflush(stderr);
        pid_t pid = fork();
        if (pid == 0) {
            alarm(CHECK_TIMEOUT);
            check_failed_ = 0;
            t[i].fn();
            fflush(stdout);
            exit(check_failed_ ? 1 : 0);   /* exit, not _exit: LeakSanitizer runs at exit */
        }
        int st = 0;
        waitpid(pid, &st, 0);
        int ok = WIFEXITED(st) && WEXITSTATUS(st) == 0;
        if (!ok && WIFSIGNALED(st)) fprintf(stderr, "  %s: signal %d\n", t[i].name, WTERMSIG(st));
        printf("%s %s\n", ok ? "PASS" : "FAIL", t[i].name);
        passed += ok;
    }
    printf("RESULT %d/%d\n", passed, n);
    return passed == n ? 0 : 1;
}
#define RUN(T) return run_tests_(T, (int)(sizeof(T) / sizeof((T)[0])))

#endif

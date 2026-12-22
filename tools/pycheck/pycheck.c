// pycheck: checks Python on the Mac the way the board does, as a fast
// filter for training data before the exact pass on the board's /check.
//
//   pycheck < program.py   one line: result, steps, heap, time_us, message (tab-separated)
//   pycheck --selftest     the board's boot self-test (pyrun_selftest.h)
//
// The interpreter, step budget and nesting limit are the board's
// (components/micropython/pyrun_core.c), so steps and nesting are exact.
// Heap, C stack and time cannot be: they are set so that the Mac is a little
// more lenient than the board, and what it refuses the board would refuse
// too. Measured with the same programs on both (2026-12-22):
//  - heap: objects take up to twice the room with 64-bit pointers (but
//    big integers less: 32-bit digits instead of 16), so twice the board's,
//    in one piece (the board's may come in several, which is only stricter);
//  - C stack per level of recursion: 1.57-1.89 times the board's, depending
//    on how the recursion goes (plain calls, methods, comprehensions,
//    sorted(key=...)), so the board's 8192-byte limit times 1.89, plus margin;
//  - speed: 26 (function calls) to 240 times (floats, done in software on the
//    board) the board's, so its 500 ms divided by 20, as CPU time.
// Every program runs in a forked child: a crash or a timeout stays there.

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "pyrun.h"
#include "pyrun_core.h"
#include "pyrun_selftest.h"

#include "py/gc.h"
#include "shared/runtime/gchelper.h"

#define HEAP_BYTES (2 * 16 * 1024) // twice PY_HEAP_BYTES in main/main.c
#define MAX_STEPS 100000           // PY_MAX_STEPS in main/main.c
#ifndef STACK_LIMIT
#define STACK_LIMIT 16500 // the board's PY_STACK_BYTES - 2048, times 1.89, plus margin
#endif
#ifndef CPU_LIMIT_MS
#define CPU_LIMIT_MS 25 // PY_TIMEOUT_MS / 20
#endif

static uint8_t heap[HEAP_BYTES];

void gc_collect(void)
{
    gc_collect_start();
    gc_helper_collect_regs_and_stack();
    gc_collect_end();
}

// an exception escaped every handler: cannot happen with pyrun_core_run()'s
// nlr_push(), but if it does the child dies and is reported as a crash
void nlr_jump_fail(void *val)
{
    (void)val;
    abort();
}

static int64_t now_us(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000;
}

static void check(const char *source, pyrun_report_t *r)
{
    int fds[2];
    memset(r, 0, sizeof(*r));
    if (pipe(fds) != 0) {
        r->result = PYRUN_ERROR;
        strcpy(r->message, "pipe failed");
        return;
    }
    int64_t start = now_us();
    pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        // CPU time, not wall clock, so many checks in parallel are judged
        // alike; SIGVTALRM ends the child
        struct itimerval limit = {{0, 0}, {CPU_LIMIT_MS / 1000, CPU_LIMIT_MS % 1000 * 1000}};
        setitimer(ITIMER_VIRTUAL, &limit, NULL);
        pyrun_report_t rep;
        int64_t run_start = now_us();
        pyrun_area_t area = {heap, sizeof(heap)};
        pyrun_core_run(source, &area, 1, STACK_LIMIT, MAX_STEPS, &rep);
        rep.time_us = now_us() - run_start; // like the board: the run, not the fork
        _exit(write(fds[1], &rep, sizeof(rep)) == sizeof(rep) ? 0 : 1);
    }
    close(fds[1]);
    size_t got = 0;
    ssize_t n;
    while (pid > 0 && got < sizeof(*r) && (n = read(fds[0], (char *)r + got, sizeof(*r) - got)) > 0) {
        got += (size_t)n;
    }
    close(fds[0]);
    int status = 0;
    if (pid > 0) {
        waitpid(pid, &status, 0);
    }
    if (got != sizeof(*r)) {
        memset(r, 0, sizeof(*r));
        if (pid > 0 && WIFSIGNALED(status) && WTERMSIG(status) == SIGVTALRM) {
            r->result = PYRUN_TIMEOUT;
        } else {
            r->result = PYRUN_ERROR;
            snprintf(r->message, sizeof(r->message), "checker crashed (status %d)", status);
        }
        r->time_us = now_us() - start;
    }
}

static void print_report(const pyrun_report_t *r)
{
    char line[256];
    pyrun_format_report(r, line, sizeof(line));
    fputs(line, stdout);
}

static int selftest(void)
{
    int ok = 0, n = sizeof(pyrun_selftest_cases) / sizeof(pyrun_selftest_cases[0]);
    for (int i = 0; i < n; i++) {
        pyrun_report_t r;
        check(pyrun_selftest_cases[i].source, &r);
        ok += r.result == pyrun_selftest_cases[i].expected;
        printf("case %d (expected %s): ", i, pyrun_result_name(pyrun_selftest_cases[i].expected));
        print_report(&r);
    }
    printf("self-test: %d/%d as expected\n", ok, n);
    return ok == n ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0) {
        return selftest();
    }
    if (argc != 1) {
        fprintf(stderr, "usage: pycheck < program.py | pycheck --selftest\n");
        return 2;
    }
    size_t len = 0, cap = 4096;
    char *source = malloc(cap);
    size_t n;
    while (source != NULL && (n = fread(source + len, 1, cap - 1 - len, stdin)) > 0) {
        len += n;
        if (len == cap - 1) {
            cap *= 2;
            source = realloc(source, cap);
        }
    }
    if (source == NULL) {
        fprintf(stderr, "pycheck: out of memory\n");
        return 2;
    }
    source[len] = '\0';
    pyrun_report_t r;
    check(source, &r);
    print_report(&r);
    free(source);
    return 0;
}

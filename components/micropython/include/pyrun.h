// Runs short, untrusted Python (a generated function plus its asserts) in
// MicroPython, each time in a fresh interpreter, with limits on steps, stack,
// heap and wall-clock time.
#pragma once

#include <stddef.h>
#include <stdint.h>

typedef enum {
    PYRUN_PASS = 0, // ran to the end: every assert held
    PYRUN_FAIL,     // an assert failed
    PYRUN_ERROR,    // syntax error or any other exception
    PYRUN_STEPS,    // step budget used up (backward jumps + returns)
    PYRUN_TIMEOUT,  // wall-clock limit, e.g. a long loop inside a built-in
    PYRUN_NOMEM,    // MemoryError: the interpreter's heap is full
} pyrun_result_t;

typedef struct {
    pyrun_result_t result;
    unsigned int steps;       // steps used
    size_t heap_used;         // interpreter heap in use at the end (garbage included)
    size_t stack_free;        // least free stack of the interpreter's task so far
    int64_t time_us;          // wall-clock time of the run, interpreter setup included
    char message[96];         // the exception, if any
} pyrun_report_t;

// Reserves the interpreter's heap and starts its task on the calling core, at
// the caller's priority. Call once. Returns 0 on success.
int pyrun_init(size_t heap_bytes, size_t stack_bytes);

// Compiles and runs source. Blocks until it ends or timeout_ms passes; one
// caller at a time. max_steps 0 means no step budget.
pyrun_result_t pyrun(const char *source, unsigned int max_steps, int timeout_ms, pyrun_report_t *report);

const char *pyrun_result_name(pyrun_result_t result);

// One line for a report, the same on the board (/check) and in tools/pycheck:
// result, steps, heap_used, time_us and message, tab-separated, ending in a
// newline. Returns its length (at most cap - 1).
size_t pyrun_format_report(const pyrun_report_t *report, char *buf, size_t cap);

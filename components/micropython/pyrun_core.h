// The platform-independent part of pyrun (see pyrun_core.c). Each platform
// also defines MicroPython's gc_collect() and nlr_jump_fail().
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "pyrun.h"

// Runs source with the n_heap areas as the interpreter's whole heap. MicroPython
// raises RuntimeError once it uses more than stack_limit bytes of C stack below
// this call. Fills everything in report but time_us and stack_free.
void pyrun_core_run(const char *source, const pyrun_area_t *heap, int n_heap, size_t stack_limit,
                    unsigned int max_steps, pyrun_report_t *report);

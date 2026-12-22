// MicroPython embedded as a checker on the board: see include/pyrun.h. The
// interpreter part is in pyrun_core.c, shared with tools/pycheck.
//
// Each run gets a task of its own, deleted when the run ends, so its stack is
// only in use inside pyrun() and can be lent memory like the heap. The task
// also lets a run always be stopped:
//  - the step budget (MICROPY_VM_HOOK_LOOP in mpconfigport.h) and the
//    wall-clock limit both set vm_abort, which unwinds past try/except;
//  - code stuck inside a C built-in (sum(range(10**9))) never reaches the VM's
//    check, so after a grace period the task is deleted mid-run.
// The task holds no locks while it runs Python (all its memory is the GC heap
// below, output goes to a buffer), and every run starts with a fresh
// interpreter, so deleting it mid-run leaves nothing behind.

#include "pyrun.h"

#include <string.h>

#include "esp_cpu.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "xtensa/hal.h"

#include "py/gc.h"
#include "py/mpstate.h"
#include "py/runtime.h"
#include "pyrun_core.h"

static pyrun_area_t s_heap[PYRUN_MAX_HEAP_AREAS];
static int s_n_heap;
static StackType_t *s_stack;
static size_t s_stack_bytes;
static StaticTask_t s_task;
static SemaphoreHandle_t s_done;
static BaseType_t s_core;
static UBaseType_t s_priority;

// the job, written by pyrun() before it wakes the worker
static const char *s_source;
static unsigned int s_max_steps;
static pyrun_report_t s_report;

// ----------------------------------------------------------------------------
// Port functions MicroPython needs

// The ESP32's register windows keep live pointers out of memory: recursing
// XCHAL_NUM_AREGS / 8 levels spills them all onto the stack before it is
// scanned. From MicroPython's ports/esp32/gccollect.c (MIT).
static void gc_collect_inner(volatile unsigned int level)
{
    if (level < XCHAL_NUM_AREGS / 8) {
        gc_collect_inner(level + 1);
    } else {
        volatile uint32_t sp = (uint32_t)esp_cpu_get_sp();
        gc_collect_root((void **)sp, ((mp_uint_t)MP_STATE_THREAD(stack_top) - sp) / sizeof(uint32_t));
    }
}

void gc_collect(void)
{
    gc_collect_start();
    gc_collect_inner(0);
    gc_collect_end();
}

// an exception escaped every handler: cannot happen with the nlr_push() in
// pyrun_core_run(), but if it does, wait to be deleted by the time limit
void nlr_jump_fail(void *val)
{
    (void)val;
    for (;;) {
        vTaskSuspend(NULL);
    }
}

static void worker_task(void *arg)
{
    (void)arg;
    // room below the limit for this task's own frames and for C calls made
    // between two of MicroPython's checks
    pyrun_core_run(s_source, s_heap, s_n_heap, s_stack_bytes - 2048, s_max_steps, &s_report);
    xSemaphoreGive(s_done);
    for (;;) {
        vTaskSuspend(NULL); // deleted by pyrun()
    }
}

int pyrun_init(const pyrun_area_t *heap, int n_heap, void *stack, size_t stack_bytes)
{
    // FreeRTOS keeps the top of the stack 16-byte aligned; align the bottom too
    uintptr_t bottom = ((uintptr_t)stack + 15) & ~(uintptr_t)15;
    size_t skip = bottom - (uintptr_t)stack;
    if (n_heap < 1 || n_heap > PYRUN_MAX_HEAP_AREAS || stack == NULL || stack_bytes < skip + 4096) {
        return -1;
    }
    s_done = xSemaphoreCreateBinary();
    if (s_done == NULL) {
        return -1;
    }
    memcpy(s_heap, heap, n_heap * sizeof(*heap));
    s_n_heap = n_heap;
    s_stack = (StackType_t *)bottom;
    s_stack_bytes = (stack_bytes - skip) & ~(size_t)15;
    // Same core and priority as the caller: while a run goes past its time
    // limit, time slicing hands the core back to pyrun() at the next tick, and
    // the task is never running when pyrun() deletes it, so FreeRTOS lets go
    // of its stack at once.
    s_core = xPortGetCoreID();
    s_priority = uxTaskPriorityGet(NULL);
    return 0;
}

pyrun_result_t pyrun(const char *source, unsigned int max_steps, int timeout_ms, pyrun_report_t *report)
{
    memset(&s_report, 0, sizeof(s_report));
    s_source = source;
    s_max_steps = max_steps;
    int64_t start = esp_timer_get_time();
    TaskHandle_t worker = s_stack == NULL ? NULL
                          : xTaskCreateStaticPinnedToCore(worker_task, "pyrun", s_stack_bytes, NULL, s_priority,
                                                          s_stack, &s_task, s_core);
    if (worker == NULL) {
        s_report.result = PYRUN_ERROR;
        strcpy(s_report.message, "cannot start the interpreter task");
    } else {
        if (xSemaphoreTake(s_done, pdMS_TO_TICKS(timeout_ms)) != pdTRUE) {
            // stop it where the VM checks: at its next backward jump
            mp_sched_vm_abort();
            if (xSemaphoreTake(s_done, pdMS_TO_TICKS(50)) != pdTRUE) {
                // inside a C built-in: deleted below, mid-run
                memset(&s_report, 0, sizeof(s_report));
            }
            s_report.result = PYRUN_TIMEOUT;
        }
        s_report.time_us = esp_timer_get_time() - start;
        s_report.stack_free = uxTaskGetStackHighWaterMark(worker);
        vTaskDelete(worker);
        xSemaphoreTake(s_done, 0); // in case it finished just before
    }
    if (report != NULL) {
        *report = s_report;
    }
    return s_report.result;
}

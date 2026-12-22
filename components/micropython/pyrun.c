// MicroPython embedded as a checker: see include/pyrun.h.
//
// The interpreter runs in its own task so a run can always be stopped:
//  - the step budget (MICROPY_VM_HOOK_LOOP in mpconfigport.h) and the
//    wall-clock limit both set vm_abort, which unwinds past try/except;
//  - code stuck inside a C built-in (sum(range(10**9))) never reaches the VM's
//    check, so after a grace period the task is deleted and started again.
// The task holds no locks while it runs Python (all its memory is the GC heap
// below, output goes to a buffer), and every run starts with a fresh
// interpreter, so deleting it mid-run leaves nothing behind.

#include "pyrun.h"

#include <string.h>

#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "xtensa/hal.h"

#include "py/compile.h"
#include "py/gc.h"
#include "py/mphal.h"
#include "py/nlr.h"
#include "py/runtime.h"
#include "py/stackctrl.h"

unsigned int pyrun_steps_left;

static uint8_t *s_heap;
static size_t s_heap_bytes, s_stack_bytes;
static TaskHandle_t s_worker;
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

// print() output is not needed: drop it
void mp_hal_stdout_tx_strn_cooked(const char *str, size_t len)
{
    (void)str;
    (void)len;
}

// an exception escaped every handler: cannot happen with the nlr_push() in
// run_job(), but if it does, wait to be deleted by the time limit
void nlr_jump_fail(void *val)
{
    (void)val;
    for (;;) {
        vTaskSuspend(NULL);
    }
}

// ----------------------------------------------------------------------------

typedef struct {
    char *buf;
    size_t len, cap;
} msg_buf_t;

static void msg_strn(void *env, const char *str, size_t len)
{
    msg_buf_t *m = env;
    size_t n = m->cap - 1 - m->len < len ? m->cap - 1 - m->len : len;
    memcpy(m->buf + m->len, str, n);
    m->len += n;
    m->buf[m->len] = '\0';
}

// The compiler recurses at least once per level of the parse tree and, unlike
// the VM and the built-ins, never checks the stack: code nested deeper than
// this is refused before it is compiled. Measured on the board, nested calls
// cost the compiler ~120 bytes of stack per level; ordinary code stays under
// ~15 levels. Walked without recursion.
#define MAX_PARSE_DEPTH 48

static bool parse_tree_too_deep(mp_parse_node_t root)
{
    struct {
        const mp_parse_node_struct_t *pns;
        size_t next;
    } stack[MAX_PARSE_DEPTH];
    if (!MP_PARSE_NODE_IS_STRUCT(root)) {
        return false;
    }
    stack[0].pns = (const mp_parse_node_struct_t *)root;
    stack[0].next = 0;
    size_t depth = 1;
    while (depth > 0) {
        const mp_parse_node_struct_t *pns = stack[depth - 1].pns;
        if (stack[depth - 1].next == MP_PARSE_NODE_STRUCT_NUM_NODES(pns)) {
            depth--;
            continue;
        }
        mp_parse_node_t child = pns->nodes[stack[depth - 1].next++];
        if (MP_PARSE_NODE_IS_STRUCT(child)) {
            if (depth == MAX_PARSE_DEPTH) {
                return true;
            }
            stack[depth].pns = (const mp_parse_node_struct_t *)child;
            stack[depth].next = 0;
            depth++;
        }
    }
    return false;
}

static pyrun_result_t classify(mp_obj_t exc)
{
    const mp_obj_type_t *type = mp_obj_get_type(exc);
    if (mp_obj_is_subclass_fast(MP_OBJ_FROM_PTR(type), MP_OBJ_FROM_PTR(&mp_type_AssertionError))) {
        return PYRUN_FAIL;
    }
    if (mp_obj_is_subclass_fast(MP_OBJ_FROM_PTR(type), MP_OBJ_FROM_PTR(&mp_type_MemoryError))) {
        return PYRUN_NOMEM;
    }
    return PYRUN_ERROR;
}

static void run_job(void)
{
    volatile int stack_top; // this frame is the bottom of everything MicroPython uses
    pyrun_report_t *r = &s_report;
    MP_STATE_THREAD(nlr_top) = NULL; // a deleted predecessor may have left it pointing at its stack
    mp_stack_set_top((void *)&stack_top);
    // room for the callers' frames and for C calls made between two checks
    mp_stack_set_limit(s_stack_bytes - 2048);
    gc_init(s_heap, s_heap + s_heap_bytes);
    mp_init();
    MP_STATE_VM(vm_abort) = false;
    pyrun_steps_left = s_max_steps;

    nlr_buf_t nlr;
    nlr.ret_val = NULL;
    if (nlr_push(&nlr) == 0) {
        nlr_set_abort(&nlr);
        mp_lexer_t *lex = mp_lexer_new_from_str_len(MP_QSTR__lt_string_gt_, s_source, strlen(s_source), 0);
        qstr source_name = lex->source_name;
        mp_parse_tree_t tree = mp_parse(lex, MP_PARSE_FILE_INPUT);
        if (parse_tree_too_deep(tree.root)) {
            mp_raise_msg(&mp_type_SyntaxError, MP_ERROR_TEXT("nested too deeply"));
        }
        mp_obj_t module_fun = mp_compile(&tree, source_name, false);
        mp_call_function_0(module_fun);
        nlr_pop();
        r->result = PYRUN_PASS;
    } else if (nlr.ret_val == NULL) {
        // vm_abort: the step budget, or pyrun() past its time limit
        r->result = pyrun_steps_left == 0 && s_max_steps != 0 ? PYRUN_STEPS : PYRUN_TIMEOUT;
    } else {
        r->result = classify(MP_OBJ_FROM_PTR(nlr.ret_val));
        msg_buf_t m = {r->message, 0, sizeof(r->message)};
        mp_print_t print = {&m, msg_strn};
        mp_obj_print_helper(&print, MP_OBJ_FROM_PTR(nlr.ret_val), PRINT_EXC);
    }
    nlr_set_abort(NULL);
    r->steps = s_max_steps - pyrun_steps_left;
    gc_info_t info;
    gc_info(&info);
    r->heap_used = info.used;
    mp_deinit();
}

static void worker_task(void *arg)
{
    (void)arg;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        run_job();
        xSemaphoreGive(s_done);
    }
}

static int start_worker(void)
{
    if (xTaskCreatePinnedToCore(worker_task, "pyrun", s_stack_bytes, NULL, s_priority, &s_worker, s_core) != pdPASS) {
        s_worker = NULL;
        return -1;
    }
    return 0;
}

int pyrun_init(size_t heap_bytes, size_t stack_bytes)
{
    s_heap = heap_caps_malloc(heap_bytes, MALLOC_CAP_8BIT);
    s_done = xSemaphoreCreateBinary();
    if (s_heap == NULL || s_done == NULL) {
        return -1;
    }
    s_heap_bytes = heap_bytes;
    s_stack_bytes = stack_bytes;
    // Same core and priority as the caller: while a run goes past its time
    // limit, time slicing hands the core back to pyrun() at the next tick, and
    // a task that is not running on another core is deleted at once.
    s_core = xPortGetCoreID();
    s_priority = uxTaskPriorityGet(NULL);
    return start_worker();
}

pyrun_result_t pyrun(const char *source, unsigned int max_steps, int timeout_ms, pyrun_report_t *report)
{
    memset(&s_report, 0, sizeof(s_report));
    if (s_worker == NULL && (s_heap == NULL || start_worker() != 0)) {
        s_report.result = PYRUN_ERROR;
        strcpy(s_report.message, "interpreter task not running");
    } else {
        s_source = source;
        s_max_steps = max_steps;
        int64_t start = esp_timer_get_time();
        xTaskNotifyGive(s_worker);
        if (xSemaphoreTake(s_done, pdMS_TO_TICKS(timeout_ms)) != pdTRUE) {
            // stop it where the VM checks: at its next backward jump
            mp_sched_vm_abort();
            if (xSemaphoreTake(s_done, pdMS_TO_TICKS(50)) != pdTRUE) {
                // inside a C built-in: delete the task, start a fresh one
                vTaskDelete(s_worker);
                s_worker = NULL;
                xSemaphoreTake(s_done, 0); // in case it finished just before
                memset(&s_report, 0, sizeof(s_report));
                start_worker(); // retried by the next call if this fails
            }
            s_report.result = PYRUN_TIMEOUT;
        }
        s_report.time_us = esp_timer_get_time() - start;
        s_report.stack_free = s_worker != NULL ? uxTaskGetStackHighWaterMark(s_worker) : 0;
    }
    if (report != NULL) {
        *report = s_report;
    }
    return s_report.result;
}

const char *pyrun_result_name(pyrun_result_t result)
{
    static const char *const names[] = {"pass", "fail", "error", "steps", "timeout", "nomem"};
    return (unsigned)result < sizeof(names) / sizeof(names[0]) ? names[result] : "?";
}

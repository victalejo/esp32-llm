// MicroPython configuration for checking generated functions on the board:
// Python semantics close to CPython (unicode str, arbitrary-precision int,
// double float), no I/O, no imports beyond built-in modules, and every run
// bounded in steps, stack and heap (see pyrun.c).
// Kept free of ESP-IDF headers: tools/gen_micropython.sh also preprocesses it
// on the host to collect the qstrs.

#include <port/mpconfigport_common.h>

#define MICROPY_CONFIG_ROM_LEVEL (MICROPY_CONFIG_ROM_LEVEL_CORE_FEATURES)

// as in the esp32 port: setjmp-based nlr, the windowed-ABI registers are
// spilled by gc_collect() in pyrun.c
#define MICROPY_NLR_SETJMP (1)
#define MICROPY_ENABLE_GC (1)
// the heap is lent in pieces: the model's idle buffers (see pyrun_init())
#define MICROPY_GC_SPLIT_HEAP (1)

#define MICROPY_LONGINT_IMPL (MICROPY_LONGINT_IMPL_MPZ)
#define MICROPY_FLOAT_IMPL (MICROPY_FLOAT_IMPL_DOUBLE)
#define MICROPY_PY_BUILTINS_STR_UNICODE (1)
#define MICROPY_PY_FSTRINGS (1)
#define MICROPY_PY_BUILTINS_STR_CENTER (1)
#define MICROPY_PY_BUILTINS_STR_PARTITION (1)
#define MICROPY_PY_BUILTINS_STR_SPLITLINES (1)
#define MICROPY_PY_BUILTINS_ROUND_INT (1)
#define MICROPY_PY_BUILTINS_FROZENSET (1)
#define MICROPY_PY_MATH_CONSTANTS (1)
#define MICROPY_PY_MATH_FACTORIAL (1)
#define MICROPY_PY_MATH_ISCLOSE (1)
#define MICROPY_ERROR_REPORTING (MICROPY_ERROR_REPORTING_NORMAL)

// nothing that reaches outside the interpreter or runs other code
#define MICROPY_ENABLE_EXTERNAL_IMPORT (0)
#define MICROPY_PY_BUILTINS_EVAL_EXEC (0)
#define MICROPY_PY_BUILTINS_COMPILE (0)
#define MICROPY_PY_BUILTINS_EXECFILE (0)
#define MICROPY_PY_BUILTINS_INPUT (0)
#define MICROPY_PY_IO (0)
#define MICROPY_PY_SYS (0)
#define MICROPY_PY_GC (0)
#define MICROPY_PY_MICROPYTHON (0)
#define MICROPY_PY_ARRAY (0)
#define MICROPY_PY_STRUCT (0)
#define MICROPY_PY_ASYNC_AWAIT (0)
#define MICROPY_PY_BUILTINS_BYTEARRAY (0)

// Limits. The step budget counts backward jumps and returns, so it cuts the
// same programs on any machine, unlike a time limit; vm_abort then unwinds
// past every try/except. At a backward jump the VM checks for the abort right
// after the hook; on a return it would not check until the next jump, which
// recursion without loops may never reach, so that hook aborts at once.
#define MICROPY_STACK_CHECK (1)
#define MICROPY_ENABLE_VM_ABORT (1)
extern unsigned int pyrun_steps_left;
#define MICROPY_VM_HOOK_LOOP                                     \
    if (pyrun_steps_left != 0 && --pyrun_steps_left == 0) {     \
        mp_sched_vm_abort();                                     \
    }
#define MICROPY_VM_HOOK_RETURN                                   \
    if (pyrun_steps_left != 0 && --pyrun_steps_left == 0) {     \
        mp_sched_vm_abort();                                     \
        mp_handle_pending(MP_HANDLE_PENDING_CALLBACKS_AND_EXCEPTIONS); \
    }

#define MICROPY_HW_BOARD_NAME "esp32-llm"
#define MICROPY_HW_MCU_NAME "ESP32"

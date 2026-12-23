// The platform-independent part of pyrun: one program in a fresh interpreter.
// Shared by the firmware (pyrun.c) and the Mac (tools/pycheck/pycheck.c), so
// both check code with the same interpreter, step budget and nesting limit.

#include "pyrun_core.h"

#include <stdio.h>
#include <string.h>

#include "py/compile.h"
#include "py/gc.h"
#include "py/mphal.h"
#include "py/nlr.h"
#include "py/runtime.h"
#include "py/stackctrl.h"

unsigned int pyrun_steps_left;

// print() output is not needed: drop it
void mp_hal_stdout_tx_strn_cooked(const char *str, size_t len)
{
    (void)str;
    (void)len;
}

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

// The rule numbers, as py/parse.c and py/compile.c build them. A node of rule
// const_object holds a Python object (a float, a big int) where the others
// hold child nodes: it is a leaf, and reading the object as children crashes
// where its bytes happen to look like a large child count (x86-64 Linux).
enum {
#define DEF_RULE(rule, comp, kind, ...) PYRUN_RULE_##rule,
#define DEF_RULE_NC(rule, kind, ...)
#include "py/grammar.h"
#undef DEF_RULE
#undef DEF_RULE_NC
    PYRUN_RULE_const_object,
};

static bool is_branch(mp_parse_node_t pn)
{
    return MP_PARSE_NODE_IS_STRUCT(pn) && !MP_PARSE_NODE_IS_STRUCT_KIND(pn, PYRUN_RULE_const_object);
}

static bool parse_tree_too_deep(mp_parse_node_t root)
{
    struct {
        const mp_parse_node_struct_t *pns;
        size_t next;
    } stack[MAX_PARSE_DEPTH];
    if (!is_branch(root)) {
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
        if (is_branch(child)) {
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

void pyrun_core_run(const char *source, const pyrun_area_t *heap, int n_heap, size_t stack_limit,
                    unsigned int max_steps, pyrun_report_t *r)
{
    volatile int stack_top; // this frame is the bottom of everything MicroPython uses
    memset(r, 0, sizeof(*r));
    MP_STATE_THREAD(nlr_top) = NULL; // a deleted predecessor may have left it pointing at its stack
    mp_stack_set_top((void *)&stack_top);
    mp_stack_set_limit(stack_limit);
    gc_init(heap[0].ptr, (uint8_t *)heap[0].ptr + heap[0].bytes);
    for (int i = 1; i < n_heap; i++) {
        gc_add(heap[i].ptr, (uint8_t *)heap[i].ptr + heap[i].bytes);
    }
    mp_init();
    MP_STATE_VM(vm_abort) = false;
    pyrun_steps_left = max_steps;

    nlr_buf_t nlr;
    nlr.ret_val = NULL;
    if (nlr_push(&nlr) == 0) {
        nlr_set_abort(&nlr);
        mp_lexer_t *lex = mp_lexer_new_from_str_len(MP_QSTR__lt_string_gt_, source, strlen(source), 0);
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
        // vm_abort: the step budget, or the platform's time limit
        r->result = pyrun_steps_left == 0 && max_steps != 0 ? PYRUN_STEPS : PYRUN_TIMEOUT;
    } else {
        r->result = classify(MP_OBJ_FROM_PTR(nlr.ret_val));
        msg_buf_t m = {r->message, 0, sizeof(r->message)};
        mp_print_t print = {&m, msg_strn};
        mp_obj_print_helper(&print, MP_OBJ_FROM_PTR(nlr.ret_val), PRINT_EXC);
    }
    nlr_set_abort(NULL);
    r->steps = max_steps - pyrun_steps_left;
    gc_info_t info;
    gc_info(&info);
    r->heap_used = info.used;
    mp_deinit();
}

const char *pyrun_result_name(pyrun_result_t result)
{
    static const char *const names[] = {"pass", "fail", "error", "steps", "timeout", "nomem"};
    return (unsigned)result < sizeof(names) / sizeof(names[0]) ? names[result] : "?";
}

size_t pyrun_format_report(const pyrun_report_t *r, char *buf, size_t cap)
{
    int n = snprintf(buf, cap, "%s\t%u\t%u\t%lld\t", pyrun_result_name(r->result), r->steps, (unsigned)r->heap_used,
                     (long long)r->time_us);
    size_t len = n < 0 ? 0 : (size_t)n < cap ? (size_t)n : cap - 1;
    // the message ends the line: no tabs or line breaks in it
    for (const char *c = r->message; *c != '\0' && len + 2 < cap; c++) {
        buf[len++] = *c == '\t' || *c == '\n' || *c == '\r' ? ' ' : *c;
    }
    if (len + 1 < cap) {
        buf[len++] = '\n';
    }
    buf[len] = '\0';
    return len;
}

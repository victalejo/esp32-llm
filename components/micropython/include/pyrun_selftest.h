// Cases that check the checker, run by the firmware at boot and by
// tools/pycheck on the Mac: each must end the way it says, and nothing may
// crash whatever the code does.
#pragma once

#include "pyrun.h"

static const struct {
    pyrun_result_t expected;
    const char *source;
} pyrun_selftest_cases[] = {
    {PYRUN_PASS, "def suma_pares(xs):\n    return sum(x for x in xs if x % 2 == 0)\n"
                 "assert suma_pares([1, 2, 3, 4]) == 6\nassert suma_pares([]) == 0\n"},
    {PYRUN_FAIL, "def mayor(a, b):\n    return a if a < b else b\nassert mayor(2, 5) == 5\n"},
    {PYRUN_ERROR, "def f(:\n    pass\n"},
    {PYRUN_ERROR, "def f(x):\n    return y\nf(1)\n"},
    {PYRUN_STEPS, "while True:\n    pass\n"},
    // the abort unwinds past a bare except
    {PYRUN_STEPS, "while True:\n    try:\n        while True:\n            pass\n    except:\n        pass\n"},
    {PYRUN_TIMEOUT, "sum(range(10 ** 9))\n"}, // inside a built-in: the task is deleted
    {PYRUN_PASS, "assert [x * x for x in range(4)] == [0, 1, 4, 9]\n"}, // and a new one works
    {PYRUN_NOMEM, "x = 'a' * 10 ** 7\n"},
    {PYRUN_PASS, "assert len('canción') == 7\nassert 2 ** 100 == 1267650600228229401496703205376\n"
                 "assert 0.1 + 0.2 == 0.30000000000000004\nassert f'{7:03d}' == '007'\n"
                 "assert sorted({'b': 1, 'a': 2}) == ['a', 'b']\nassert 'a,b'.split(',') == ['a', 'b']\n"},
    // strings over 10 characters and floats are parse nodes that hold an
    // object, not children: the nesting check must not walk into them
    {PYRUN_PASS, "assert ' '.join(reversed('una frase larga'.split())) == 'larga frase una'\n"
                 "assert 1.5 * 2 == 3.0\n"},
    // The compiler recurses per level of nesting and never checks the stack:
    // pyrun refuses code nested deeper than its limit before compiling it.
    {PYRUN_PASS, "x = [[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]\n"},
    {PYRUN_ERROR, "x = [[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]\n"},
    {PYRUN_PASS, "x = abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(1))))))))))))))))))))\n"},
    {PYRUN_ERROR, "x = abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(abs(1))))))))))))))))))))))))))))))\n"},
    // recursion: a loop-free program is cut by the step budget, a deep one by
    // the stack check; the ValueError reports how deep it got
    {PYRUN_PASS, "def f(n):\n    return 0 if n == 0 else 1 + f(n - 1)\nassert f(20) == 20\n"},
    {PYRUN_STEPS, "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\nfib(25)\n"},
    {PYRUN_ERROR, "d = 0\ndef f(n):\n    global d\n    d = n\n    f(n + 1)\ntry:\n    f(1)\nexcept RuntimeError:\n    raise ValueError(d)\n"},
};

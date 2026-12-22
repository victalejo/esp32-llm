// Serial stand-in for main/parallel_esp.c in host builds.
#include "parallel.h"

int parallel_init(void)
{
    return 0;
}

void parallel_for(parallel_fn fn, void *ctx, int n)
{
    fn(ctx, 0, n);
}

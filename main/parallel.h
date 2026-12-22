// Minimal two-way parallel-for. The firmware runs half of each range on a
// worker pinned to the other core (parallel_esp.c); host builds link a serial
// implementation (test/parallel_host.c).
#pragma once

// Processes items [start, end) of a job.
typedef void (*parallel_fn)(void *ctx, int start, int end);

// Starts the worker; parallel_for runs serially until this succeeds.
int parallel_init(void);
// Runs fn over [0, n), split between the calling core and the worker.
// Returns when both halves are done.
void parallel_for(parallel_fn fn, void *ctx, int n);

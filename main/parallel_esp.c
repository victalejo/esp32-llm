#include "parallel.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static TaskHandle_t s_worker;
static TaskHandle_t s_caller;
static parallel_fn s_fn;
static void *s_ctx;
static int s_start, s_end;

static void worker_task(void *arg)
{
    (void)arg;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        s_fn(s_ctx, s_start, s_end);
        xTaskNotifyGive(s_caller);
    }
}

int parallel_init(void)
{
    if (s_worker != NULL) {
        return 0;
    }
    // pin to the core the caller is not on
    BaseType_t core = xPortGetCoreID() == 0 ? 1 : 0;
    BaseType_t ok = xTaskCreatePinnedToCore(worker_task, "llm_worker", 4096, NULL,
                                            uxTaskPriorityGet(NULL), &s_worker, core);
    return ok == pdPASS ? 0 : -1;
}

void parallel_for(parallel_fn fn, void *ctx, int n)
{
    if (s_worker == NULL || n < 2) {
        fn(ctx, 0, n);
        return;
    }
    int mid = n / 2;
    // the notification is a full barrier, so the worker sees these writes
    s_fn = fn;
    s_ctx = ctx;
    s_start = mid;
    s_end = n;
    s_caller = xTaskGetCurrentTaskHandle();
    xTaskNotifyGive(s_worker);
    fn(ctx, 0, mid);
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
}

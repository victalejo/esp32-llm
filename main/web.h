// Wi-Fi station, mDNS name and the HTTP server of the web UI.
#pragma once

#include <stddef.h>

#include "esp_http_server.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"

#define WEB_PROMPT_MAX 256 // bytes of prompt accepted from the page
#define WEB_CHECK_MAX 4096 // bytes of Python accepted by /check

typedef enum {
    WEB_JOB_GENERATE, // POST /generate: a story from text
    WEB_JOB_CHECK,    // POST /check: run text as Python under pyrun's limits
} web_job_kind_t;

typedef struct {
    httpd_req_t *req; // async copy, owned by whoever runs the job
    web_job_kind_t kind;
    int steps;         // generate only
    float temperature; // generate only
    char text[];       // the request body, NUL-terminated
} web_job_t;

// Connects to the Wi-Fi network given at build time and serves the page.
// Each request for a generation or a check arrives on jobs (a queue of
// web_job_t *); only one is accepted at a time, others get 503 until
// web_job_done(). Returns 0 if the server is up.
int web_start(QueueHandle_t jobs);
// Sends part of the response body; returns 0, or -1 if the client went away.
int web_send(web_job_t *job, const char *data, size_t len);
// Ends the response, frees the job and accepts the next request.
void web_job_done(web_job_t *job);

// Wi-Fi station, mDNS name and the HTTP server of the web UI.
#pragma once

#include <stddef.h>

#include "esp_http_server.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"

#define WEB_PROMPT_MAX 256 // bytes of prompt accepted from the page

typedef struct {
    httpd_req_t *req; // async copy, owned by whoever runs the job
    char prompt[WEB_PROMPT_MAX + 1];
    int steps;
    float temperature;
} web_job_t;

// Connects to the Wi-Fi network given at build time and serves the page.
// Each generation request arrives on jobs (a queue of web_job_t *); only one
// is accepted at a time, others get 503 until web_job_done(). Returns 0 if
// the server is up.
int web_start(QueueHandle_t jobs);
// Sends part of the response body; returns 0, or -1 if the client went away.
int web_send(web_job_t *job, const char *data, size_t len);
// Ends the response, frees the job and accepts the next request.
void web_job_done(web_job_t *job);

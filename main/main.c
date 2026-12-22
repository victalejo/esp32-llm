#include <stdio.h>
#include "esp_log.h"
#include "esp_partition.h"

static const char *TAG = "llm";

void app_main(void)
{
    const esp_partition_t *model = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, 0x40, "model");
    if (model == NULL) {
        ESP_LOGE(TAG, "model partition not found");
        return;
    }
    ESP_LOGI(TAG, "model partition at 0x%lx, %lu bytes",
             (unsigned long)model->address, (unsigned long)model->size);
}

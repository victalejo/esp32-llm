# esp32-llm

Un modelo de lenguaje pequeño ejecutándose completamente dentro de un ESP32 clásico
(ESP32-D0WD-V3, 520 KB de SRAM, 4 MB de flash), sin Wi-Fi ni nube.

## Hoja de ruta

1. Portar la inferencia de `llama2.c` con `stories260K` (int8) y salida por serie.
2. Medir tokens/s y optimizar: dos núcleos, código crítico en IRAM, flash en QIO a 80 MHz.
3. Entrenar un modelo propio en español, del tamaño máximo que quepa en flash.
4. Interfaz web servida por la propia placa.

## Modelo

[`victalejocj/esp32-llm-es-int4`](https://huggingface.co/victalejocj/esp32-llm-es-int4): 2,5M de parámetros,
entrenado con TinyStories en español y ajustado para pesos int4. En la placa genera 13,9 tokens/s con el
prompt «Había una vez», con una imagen de 1,44 MB.

```sh
curl -LO https://huggingface.co/victalejocj/esp32-llm-es-int4/resolve/main/model.bin
curl -LO https://huggingface.co/victalejocj/esp32-llm-es-int4/resolve/main/tok.bin
DTYPE=q4 tools/flash_model.sh model.bin tok.bin
```

La versión int8, [`victalejocj/esp32-llm-es`](https://huggingface.co/victalejocj/esp32-llm-es), es algo mejor
(pérdida 1,406 frente a 1,447) y más lenta: unos 9 tokens/s (medido antes de las optimizaciones de int4 y `expf`), con
`tools/flash_model.sh` (q8 por defecto).

## Estructura

- `main/`: firmware (ESP-IDF).
- `partitions.csv`: app de 1 MB y una partición `model` de ~2.9 MB para los pesos.
- `tools/`: scripts del lado del Mac (exportación, cuantización, verificación).

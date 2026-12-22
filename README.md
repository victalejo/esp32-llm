# esp32-llm

Un modelo de lenguaje pequeño ejecutándose completamente dentro de un ESP32 clásico
(ESP32-D0WD-V3, 520 KB de SRAM, 4 MB de flash), sin Wi-Fi ni nube.

## Hoja de ruta

1. Portar la inferencia de `llama2.c` con `stories260K` (int8) y salida por serie.
2. Medir tokens/s y optimizar: dos núcleos, código crítico en IRAM, flash en QIO a 80 MHz.
3. Entrenar un modelo propio en español, del tamaño máximo que quepa en flash.
4. Interfaz web servida por la propia placa.

## Estructura

- `main/`: firmware (ESP-IDF).
- `partitions.csv`: app de 1 MB y una partición `model` de ~2.9 MB para los pesos.
- `tools/`: scripts del lado del Mac (exportación, cuantización, verificación).

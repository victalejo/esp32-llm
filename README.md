# esp32-llm

Un modelo de lenguaje pequeño ejecutándose completamente dentro de un ESP32 clásico
(ESP32-D0WD-V3, 520 KB de SRAM, 4 MB de flash), sin nube: la propia placa sirve una página web para
escribir cuentos desde el navegador.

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

## Interfaz web

La placa se une a tu red Wi-Fi y sirve una página en `http://esp32-llm.local/` (o en la IP que imprime por
serie al conectarse): escribes el comienzo del cuento, eliges longitud y temperatura, y el texto aparece
token a token.

Las credenciales se leen del entorno al configurar el proyecto y solo quedan en `build/`, fuera de git:

```sh
WIFI_SSID='mi-red' WIFI_PASSWORD='mi-clave' idf.py reconfigure build flash
```

Sin `WIFI_SSID` el firmware no arranca el Wi-Fi y solo genera el cuento de ejemplo por serie. La página no
tiene contraseña: cualquiera en tu red puede usarla, y la placa atiende un cuento a la vez.

## Verificador de Python

Primer paso hacia un modelo que escriba código: el firmware incluye MicroPython (v1.29.0, MIT) para
ejecutar en la propia placa una función generada junto con sus `assert`. Cada ejecución arranca un
intérprete nuevo y tiene límites: 100 000 pasos (saltos hacia atrás y retornos; el corte no se puede
atrapar con `try`), 16 KB de heap, pila de C con chequeo (unos 25 niveles de recursión) y 500 ms de reloj.
Cada ejecución corre en una tarea propia que se borra al terminar, también a mitad de camino si el código se
queda dentro de una función de C, como `sum(range(10**9))`. Al arrancar, la placa corre una prueba de casos
buenos y hostiles y la imprime por serie.

Cuesta 140 KB de flash y casi nada de RAM: el heap y la pila del intérprete (26 KB) se los presta el modelo.
Entre una generación y otra, el KV cache, los logits y las puntuaciones de atención no guardan nada, porque
cada secuencia los reescribe desde la posición 0 antes de leerlos, y las verificaciones solo corren en ese
intervalo. Una verificación típica tarda 2-6 ms. La página también
acepta `POST /check` con un programa (hasta 4 KB) y responde una línea: resultado (`pass`, `fail`,
`error`, `steps`, `timeout`, `nomem`), pasos, heap, microsegundos y mensaje.

Para filtrar datos de entrenamiento, `tools/pycheck` compila el mismo intérprete en el Mac (unas 1000
verificaciones/s) con límites un poco más holgados que los de la placa, medidos con los mismos programas
en ambos lados: lo que rechaza, la placa también lo rechazaría. La pasada final se hace en la placa
(unas 45/s):

```sh
tools/pycheck/build.sh
# una tarea por línea: {"program": "def f(x): ...\nassert f(1) == 2\n"}
tools/pycheck/pycheck.py < tareas.jsonl > en_mac.jsonl
tools/pycheck/pycheck.py --board http://esp32-llm.local < aprobadas.jsonl > en_placa.jsonl
```

## Estructura

- `main/`: firmware (ESP-IDF).
- `components/micropython/`: MicroPython embebido (generado por `tools/gen_micropython.sh`) y `pyrun`, que
  ejecuta código bajo esos límites; `pyrun_core.c` lo comparten la placa y `tools/pycheck`.
- `partitions.csv`: app de 1,25 MB y una partición `model` de ~2,7 MB para los pesos, en `0x150000`.
  Las versiones hasta `cd9286d` la tenían en `0x110000`: al actualizar, vuelve a grabar el modelo.
- `tools/`: scripts del lado del Mac (exportación, cuantización, verificación).

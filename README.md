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
verificaciones/s; en Linux, con `CC=gcc`) con límites un poco más holgados que los de la placa, medidos con los mismos programas
en ambos lados: lo que rechaza, la placa también lo rechazaría. La pasada final se hace en la placa
(unas 45/s):

```sh
tools/pycheck/build.sh
# una tarea por línea: {"program": "def f(x): ...\nassert f(1) == 2\n"}
tools/pycheck/pycheck.py < tareas.jsonl > en_mac.jsonl
tools/pycheck/pycheck.py --board http://esp32-llm.local < aprobadas.jsonl > en_placa.jsonl
```

## Datos para el modelo de código

El siguiente modelo reemplaza al de cuentos y escribe funciones de Python. Recibe en español qué función se
quiere junto con la línea `def nombre(params):` y escribe el cuerpo. La placa lo prueba con `assert` ocultos
y vuelve a muestrear si falla. Los datos salen solo de fuentes con licencia permisiva y se preparan con
herramientas gratuitas (`tools/data/`):

- `gen_tasks.py`: problemas propios en español (listas, textos, números, diccionarios, matrices), cada uno
  con varias redacciones y soluciones. Los `assert` salen de ejecutar la solución. Se agota en unos 128 000
  problemas con ~14 000 cuerpos distintos: es la base en español, no el grueso.
- `fetch_sources.py`: todo MBPP. De AceCode-87K y OpenCodeInstruct, lo que `pyclean.py` reduce a una sola
  función sin imports, con al menos dos tests: quedan 32 194 de 87 149 y 602 965 de 5 millones. De AceCode
  solo se toman soluciones de modelos Apache-2.0 (Qwen2.5-Coder, Mistral-7B-Instruct-v0.3).
- `build_corpus.py programs` reescribe el código en un solo estilo (sin docstrings, anotaciones ni
  comentarios) y arma el programa a verificar. `tools/pycheck` se queda con lo que corre en MicroPython:
  el 90 %. El resto usa métodos que MicroPython no tiene (`str.isalnum`, slicing con paso), recursión más
  honda que la de la placa o asserts que fallan.
- `translate.py` traduce los enunciados con `opus-mt-tc-big-en-es` (beam 4) en una GPU de Colab. Protege lo
  que va entre comillas y comillas invertidas, y deja sin traducir los enunciados que el verificador rechazó.
- `build_corpus.py build` deduplica y saca del entrenamiento lo que se parece a MBPP test (10 palabras
  seguidas o un `assert` en común). Después separa train, validation y test.

| Split | Generador | MBPP | AceCode | OpenCodeInstruct | Total |
|---|---:|---:|---:|---:|---:|
| train | 125 768 | 226 | 29 555 | 482 292 | 637 841 |
| validation | 1 445 | 55 | 290 | 4 735 | 6 525 |
| test | 1 369 | 421 | | | 1 790 |

Train suma unos 390 millones de caracteres: el 88 % es de OpenCodeInstruct y el 7 %, del generador. test es
MBPP test (los 421 problemas que MicroPython corre) más redacciones del generador que no aparecen en train.
El corpus está en Hugging Face como dataset privado (`victalejocj/esp32-llm-code-es`).

```sh
tools/data/gen_tasks.py -n 200000 -o gen.jsonl
uv run tools/data/fetch_sources.py mbpp -o mbpp.jsonl     # y acecode / oci, mejor en Colab
tools/data/build_corpus.py programs gen.jsonl mbpp.jsonl acecode.jsonl oci.jsonl > progs.jsonl
tools/pycheck/pycheck.py < progs.jsonl > checked.jsonl
uv run tools/data/translate.py checked.jsonl -o translated.jsonl   # en GPU
tools/data/build_corpus.py build translated.jsonl -o corpus/
```

Atribuciones: [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) (Google Research,
CC-BY-4.0), [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) (NVIDIA, CC-BY-4.0)
y [AceCode-87K](https://huggingface.co/datasets/TIGER-Lab/AceCode-87K) (TIGER-Lab, MIT). Los enunciados se
recortaron y se tradujeron con [opus-mt-tc-big-en-es](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-es)
(Helsinki-NLP, CC-BY-4.0), y el código se reescribió.

## Estructura

- `main/`: firmware (ESP-IDF).
- `components/micropython/`: MicroPython embebido (generado por `tools/gen_micropython.sh`) y `pyrun`, que
  ejecuta código bajo esos límites; `pyrun_core.c` lo comparten la placa y `tools/pycheck`.
- `partitions.csv`: app de 1,25 MB y una partición `model` de ~2,7 MB para los pesos, en `0x150000`.
  Las versiones hasta `cd9286d` la tenían en `0x110000`: al actualizar, vuelve a grabar el modelo.
- `tools/`: scripts del lado del Mac (exportación, cuantización, verificación).
- `tools/data/`: preparación de los datos del modelo de código.

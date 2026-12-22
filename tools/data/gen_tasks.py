#!/usr/bin/env python3
"""Generate small Python programming problems in Spanish, with solutions and tests.

Each problem comes from a task type (list aggregates, strings, numbers,
dictionaries, ...) with its constants drawn at random, one of several Spanish
wordings, one of several equivalent solutions and random names, so the same
task shows up phrased and solved in different ways. The tests come from
running the solution in CPython on random inputs; tools/pycheck then keeps
what MicroPython on the board agrees with.

  gen_tasks.py -n 100000 --seed 1 -o gen.jsonl

Rows: id, source ("gen"), license, split, task, signature, prompt_es, code,
tests, setup. The split depends only on the signature (task, constants and
wording), so validation and test hold wordings of tasks never seen in
training under those words.
"""
import argparse
import copy
import hashlib
import json
import random
import string
import sys

# ----------------------------------------------------------------------------
# Inputs

WORDS = [
    "casa", "perro", "gato", "mesa", "silla", "libro", "agua", "fuego", "tierra", "cielo", "luna",
    "sol", "mar", "rio", "arbol", "flor", "hoja", "camino", "puerta", "ventana", "ciudad", "pueblo",
    "campo", "calle", "coche", "tren", "barco", "avion", "nube", "lluvia", "nieve", "viento",
    "piedra", "papel", "lapiz", "escuela", "maestro", "amigo", "hermano", "madre", "padre",
    "familia", "nombre", "tiempo", "dia", "noche", "tarde", "semana", "mes", "verano", "invierno",
    "comida", "pan", "leche", "queso", "fruta", "manzana", "pera", "uva", "naranja", "limon",
    "cafe", "azul", "rojo", "verde", "negro", "blanco", "grande", "pequeno", "nuevo", "viejo",
    "alto", "bajo", "largo", "corto", "feliz", "triste", "rapido", "lento", "fuerte", "claro",
    "oscuro", "bueno", "malo", "mano", "pie", "ojo", "boca", "cabeza", "juego", "pelota", "musica",
    "cancion", "baile", "fiesta", "regalo", "carta", "mapa", "reloj", "llave", "caja", "bolsa",
    "camisa", "zapato", "sombrero", "raton", "pato", "oso", "lobo", "zorro", "tigre", "leon",
    "mono", "loro", "pez", "delfin", "ballena", "abeja", "hormiga", "rana", "tortuga", "caballo",
    "vaca", "cerdo", "oveja", "gallina", "conejo",
]
ACCENTED = [
    "canción", "camión", "árbol", "café", "jardín", "corazón", "ratón", "lápiz", "azúcar", "música",
    "avión", "limón", "niño", "año", "mañana",
]
PALINDROMES = [
    "oso", "radar", "reconocer", "anilina", "salas", "somos", "rotor", "ala", "ana", "sometemos",
    "seres", "solos",
]
PALINDROME_PHRASES = ["anita lava la tina", "la ruta natural", "amo la paloma", "yo hago yoga hoy"]


def int_list(rng, lo=-10, hi=20, min_len=0, max_len=8):
    return [rng.randint(lo, hi) for _ in range(rng.randint(min_len, max_len))]


def word(rng, accents=False):
    if accents and rng.random() < 0.3:
        return rng.choice(ACCENTED)
    return rng.choice(WORDS)


def phrase(rng, min_words=1, max_words=6, accents=False, caps=False):
    words = [word(rng, accents) for _ in range(rng.randint(min_words, max_words))]
    if caps:
        words = [w.capitalize() if rng.random() < 0.3 else w for w in words]
    return " ".join(words)


def word_list(rng, min_len=0, max_len=6):
    return [word(rng) for _ in range(rng.randint(min_len, max_len))]


def same_length_lists(rng):
    n = rng.randint(0, 6)
    return int_list(rng, -5, 9, n, n), int_list(rng, -5, 9, n, n)


def one_missing(rng):
    n = rng.randint(1, 9)
    missing = rng.randint(1, n)
    return rng.sample([i for i in range(1, n + 1) if i != missing], n - 1)


def maybe_anagram(rng):
    w = word(rng)
    return w, "".join(rng.sample(w, len(w))) if rng.random() < 0.5 else word(rng)


def keys_and_values(rng):
    n = rng.randint(0, 4)
    return rng.sample(WORDS, n), [rng.randint(0, 9) for _ in range(n)]


# ----------------------------------------------------------------------------
# Task types: names, wordings and solutions ($f is the function, $a, $b the
# parameters, other $names the constants drawn by consts)

class Task:
    def __init__(self, sig, names, params, prompts, codes, inputs, consts=None, float_out=False, weight=1.0):
        self.sig, self.names, self.params = sig, names, params
        self.prompts, self.codes, self.inputs = prompts, codes, inputs
        self.consts = consts or (lambda rng: {})
        self.float_out, self.weight = float_out, weight


NUMS = [["numeros"], ["lista"], ["nums"], ["valores"], ["xs"], ["datos"]]
TEXT = [["texto"], ["cadena"], ["s"], ["frase"]]
WORD = [["palabra"], ["texto"], ["s"], ["cadena"]]
N = [["n"], ["numero"], ["num"], ["x"]]
WLIST = [["palabras"], ["lista"], ["words"]]

TASKS = []


def task(*args, **kwargs):
    TASKS.append(Task(*args, **kwargs))


def lists_of(rng, k=5, **kw):
    return [(int_list(rng, **kw),) for _ in range(k)]


# --- lists -------------------------------------------------------------------

task("list_dedupe", ["quitar_duplicados", "sin_repetidos", "eliminar_repetidos", "unique"], NUMS,
     ["Escribe una función que reciba una lista y devuelva otra sin elementos repetidos, conservando el orden en que aparecen.",
      "Elimina los elementos duplicados de una lista manteniendo el orden original.",
      "Devuelve una nueva lista con cada elemento una sola vez, en el orden de su primera aparición."],
     ["""
def $f($a):
    vistos = []
    for x in $a:
        if x not in vistos:
            vistos.append(x)
    return vistos
""", """
def $f($a):
    resultado = []
    vistos = set()
    for x in $a:
        if x not in vistos:
            vistos.add(x)
            resultado.append(x)
    return resultado
"""],
     lambda rng, c: lists_of(rng, lo=0, hi=6))

task("list_reverse", ["invertir_lista", "al_reves", "reverse_list", "voltear"], NUMS,
     ["Escribe una función que devuelva los elementos de una lista en orden inverso, sin modificar la original.",
      "Invierte el orden de una lista y devuelve el resultado como una lista nueva.",
      "Dada una lista, devuelve otra con los mismos elementos del último al primero."],
     ["""
def $f($a):
    return $a[::-1]
""", """
def $f($a):
    resultado = []
    for x in $a:
        resultado.insert(0, x)
    return resultado
""", """
def $f($a):
    return list(reversed($a))
"""],
     lambda rng, c: lists_of(rng))

task("list_rotate_left", ["rotar_izquierda", "rotar", "rotate_left"], [["lista", "k"], ["xs", "k"], ["numeros", "n"]],
     ["Escribe una función que rote una lista $b posiciones a la izquierda: los primeros elementos pasan al final.",
      "Rota una lista hacia la izquierda el número de posiciones indicado. Si la lista está vacía, devuelve una lista vacía.",
      "Mueve los primeros k elementos de una lista al final, conservando su orden."],
     ["""
def $f($a, $b):
    if not $a:
        return []
    $b = $b % len($a)
    return $a[$b:] + $a[:$b]
""", """
def $f($a, $b):
    resultado = list($a)
    for _ in range($b % len($a) if $a else 0):
        resultado.append(resultado.pop(0))
    return resultado
"""],
     lambda rng, c: [(int_list(rng, 0, 9, 0, 7), rng.randint(0, 9)) for _ in range(5)])

task("list_chunks", ["dividir_en_grupos", "trozos", "chunks", "partir_lista"], [["lista", "k"], ["xs", "n"], ["numeros", "tamano"]],
     ["Escribe una función que divida una lista en sublistas de tamaño k; la última puede ser más corta.",
      "Parte una lista en grupos consecutivos del tamaño indicado y devuelve la lista de grupos.",
      "Devuelve una lista de listas con los elementos agrupados de k en k, en orden."],
     ["""
def $f($a, $b):
    return [$a[i:i + $b] for i in range(0, len($a), $b)]
""", """
def $f($a, $b):
    grupos = []
    for i in range(0, len($a), $b):
        grupos.append($a[i:i + $b])
    return grupos
"""],
     lambda rng, c: [(int_list(rng, 0, 9, 0, 9), rng.randint(1, 4)) for _ in range(5)])

task("list_flatten", ["aplanar", "flatten", "unir_listas"], [["listas"], ["matriz"], ["lol"]],
     ["Escribe una función que reciba una lista de listas y devuelva una sola lista con todos los elementos, en orden.",
      "Aplana una lista de listas en una lista simple.",
      "Junta en una sola lista los elementos de varias listas anidadas un nivel."],
     ["""
def $f($a):
    resultado = []
    for fila in $a:
        resultado.extend(fila)
    return resultado
""", """
def $f($a):
    return [x for fila in $a for x in fila]
"""],
     lambda rng, c: [([int_list(rng, 0, 9, 0, 3) for _ in range(rng.randint(0, 4))],) for _ in range(5)])

task("list_prefix_sums", ["sumas_acumuladas", "acumulado", "running_sum", "suma_parcial"], NUMS,
     ["Escribe una función que devuelva las sumas acumuladas de una lista: el elemento i es la suma de los primeros i+1 elementos.",
      "Calcula la suma acumulada de una lista de números.",
      "Devuelve una lista donde cada posición tiene la suma de todos los elementos hasta esa posición, incluida."],
     ["""
def $f($a):
    resultado = []
    total = 0
    for x in $a:
        total += x
        resultado.append(total)
    return resultado
""", """
def $f($a):
    return [sum($a[:i + 1]) for i in range(len($a))]
"""],
     lambda rng, c: lists_of(rng))

task("list_diffs", ["diferencias", "diferencias_consecutivas", "diffs"], NUMS,
     ["Escribe una función que devuelva la lista de diferencias entre cada elemento y el anterior.",
      "Dada una lista de números, calcula la diferencia entre cada par de elementos consecutivos (siguiente menos actual).",
      "Devuelve las diferencias consecutivas de una lista; si tiene menos de dos elementos, devuelve una lista vacía."],
     ["""
def $f($a):
    return [$a[i + 1] - $a[i] for i in range(len($a) - 1)]
""", """
def $f($a):
    resultado = []
    for i in range(1, len($a)):
        resultado.append($a[i] - $a[i - 1])
    return resultado
"""],
     lambda rng, c: lists_of(rng))

task("list_range_span", ["rango", "diferencia_max_min", "amplitud", "spread"], NUMS,
     ["Escribe una función que devuelva la diferencia entre el mayor y el menor elemento de una lista no vacía.",
      "Calcula el máximo menos el mínimo de una lista de números.",
      "Devuelve la distancia entre el valor más grande y el más pequeño de una lista."],
     ["""
def $f($a):
    return max($a) - min($a)
""", """
def $f($a):
    mayor = menor = $a[0]
    for x in $a:
        if x > mayor:
            mayor = x
        if x < menor:
            menor = x
    return mayor - menor
"""],
     lambda rng, c: lists_of(rng, min_len=1))

task("list_second_largest", ["segundo_mayor", "second_largest", "segundo_maximo"], NUMS,
     ["Escribe una función que devuelva el segundo valor más grande distinto de una lista, o None si no existe.",
      "Encuentra el segundo mayor elemento de una lista sin contar repetidos. Si no hay, devuelve None.",
      "Devuelve el segundo número más grande entre los valores distintos de la lista, o None."],
     ["""
def $f($a):
    distintos = sorted(set($a))
    if len(distintos) < 2:
        return None
    return distintos[-2]
""", """
def $f($a):
    primero = segundo = None
    for x in $a:
        if primero is None or x > primero:
            primero, segundo = x, primero
        elif x != primero and (segundo is None or x > segundo):
            segundo = x
    return segundo
"""],
     lambda rng, c: lists_of(rng, lo=0, hi=9))

task("list_argmax", ["indice_del_maximo", "posicion_mayor", "argmax"], NUMS,
     ["Escribe una función que devuelva la posición del mayor elemento de una lista no vacía; si se repite, la primera.",
      "Devuelve el índice donde está el valor máximo de la lista (el primero si hay empate).",
      "Encuentra en qué posición está el número más grande de una lista."],
     ["""
def $f($a):
    mejor = 0
    for i in range(1, len($a)):
        if $a[i] > $a[mejor]:
            mejor = i
    return mejor
""", """
def $f($a):
    return $a.index(max($a))
"""],
     lambda rng, c: lists_of(rng, lo=0, hi=9, min_len=1))

task("list_positions", ["posiciones", "indices_de", "find_all"], [["lista", "x"], ["xs", "valor"], ["numeros", "objetivo"]],
     ["Escribe una función que devuelva todas las posiciones en las que aparece un valor dentro de una lista.",
      "Devuelve la lista de índices donde la lista contiene el valor buscado.",
      "Encuentra todos los índices de un elemento en una lista; si no aparece, devuelve una lista vacía."],
     ["""
def $f($a, $b):
    return [i for i in range(len($a)) if $a[i] == $b]
""", """
def $f($a, $b):
    resultado = []
    for i, y in enumerate($a):
        if y == $b:
            resultado.append(i)
    return resultado
"""],
     lambda rng, c: [(int_list(rng, 0, 4, 0, 8), rng.randint(0, 4)) for _ in range(5)])

task("list_swap_ends", ["intercambiar_extremos", "swap_ends", "cambiar_primero_ultimo"], NUMS,
     ["Escribe una función que devuelva una copia de la lista con el primer y el último elemento intercambiados.",
      "Intercambia el primer y el último elemento de una lista (devuelve una lista nueva). Si tiene menos de dos elementos, devuélvela igual.",
      "Devuelve la lista con sus extremos cambiados de lugar."],
     ["""
def $f($a):
    if len($a) < 2:
        return list($a)
    return [$a[-1]] + $a[1:-1] + [$a[0]]
""", """
def $f($a):
    resultado = list($a)
    if len(resultado) >= 2:
        resultado[0], resultado[-1] = resultado[-1], resultado[0]
    return resultado
"""],
     lambda rng, c: lists_of(rng))

task("list_is_sorted", ["esta_ordenada", "es_creciente", "is_sorted", "ordenada"], NUMS,
     ["Escribe una función que diga si una lista está ordenada de menor a mayor (se permiten valores iguales).",
      "Devuelve True si los elementos de la lista están en orden no decreciente y False si no.",
      "Comprueba si una lista de números está ordenada de forma ascendente."],
     ["""
def $f($a):
    for i in range(len($a) - 1):
        if $a[i] > $a[i + 1]:
            return False
    return True
""", """
def $f($a):
    return $a == sorted($a)
""", """
def $f($a):
    return all($a[i] <= $a[i + 1] for i in range(len($a) - 1))
"""],
     lambda rng, c: [(sorted(int_list(rng)) if rng.random() < 0.5 else int_list(rng),) for _ in range(6)])

task("list_merge_sorted", ["mezclar_ordenadas", "merge", "unir_ordenadas"], [["a", "b"], ["xs", "ys"], ["lista1", "lista2"]],
     ["Escribe una función que mezcle dos listas ordenadas en una sola lista ordenada, sin usar sort.",
      "Combina dos listas ya ordenadas de menor a mayor en una nueva lista también ordenada.",
      "Une dos listas ordenadas recorriéndolas a la vez y devuelve el resultado ordenado."],
     ["""
def $f($a, $b):
    i = j = 0
    resultado = []
    while i < len($a) and j < len($b):
        if $a[i] <= $b[j]:
            resultado.append($a[i])
            i += 1
        else:
            resultado.append($b[j])
            j += 1
    return resultado + $a[i:] + $b[j:]
"""],
     lambda rng, c: [(sorted(int_list(rng, 0, 20)), sorted(int_list(rng, 0, 20))) for _ in range(5)])

task("list_intersection", ["interseccion", "comunes", "elementos_comunes", "common"], [["a", "b"], ["xs", "ys"], ["lista1", "lista2"]],
     ["Escribe una función que devuelva los elementos de la primera lista que también están en la segunda, sin repetir y en el orden de la primera.",
      "Encuentra los elementos comunes a dos listas, en el orden en que aparecen en la primera y sin duplicados.",
      "Devuelve la intersección de dos listas conservando el orden de la primera."],
     ["""
def $f($a, $b):
    resultado = []
    for x in $a:
        if x in $b and x not in resultado:
            resultado.append(x)
    return resultado
"""],
     lambda rng, c: [(int_list(rng, 0, 8), int_list(rng, 0, 8)) for _ in range(5)])

task("list_difference", ["diferencia_listas", "solo_en_primera", "difference"], [["a", "b"], ["xs", "ys"], ["lista1", "lista2"]],
     ["Escribe una función que devuelva los elementos de la primera lista que no están en la segunda, en orden.",
      "Devuelve los valores de una lista que no aparecen en otra, conservando el orden y las repeticiones.",
      "Quita de la primera lista todos los elementos que aparezcan en la segunda."],
     ["""
def $f($a, $b):
    return [x for x in $a if x not in $b]
""", """
def $f($a, $b):
    resultado = []
    for x in $a:
        if x not in $b:
            resultado.append(x)
    return resultado
"""],
     lambda rng, c: [(int_list(rng, 0, 8), int_list(rng, 0, 8)) for _ in range(5)])

task("list_add_pairwise", ["sumar_listas", "suma_elemento_a_elemento", "add_lists"], [["a", "b"], ["xs", "ys"], ["lista1", "lista2"]],
     ["Escribe una función que sume dos listas de la misma longitud elemento a elemento.",
      "Devuelve una lista donde cada posición es la suma de los elementos de las dos listas en esa posición.",
      "Suma posición por posición dos listas del mismo tamaño."],
     ["""
def $f($a, $b):
    return [$a[i] + $b[i] for i in range(len($a))]
""", """
def $f($a, $b):
    return [x + y for x, y in zip($a, $b)]
"""],
     lambda rng, c: [same_length_lists(rng) for _ in range(5)])

task("list_zeros_to_end", ["ceros_al_final", "mover_ceros", "move_zeros"], NUMS,
     ["Escribe una función que mueva todos los ceros de una lista al final, manteniendo el orden de los demás elementos.",
      "Devuelve la lista con los ceros al final y el resto de los números en su orden original.",
      "Pasa los ceros de una lista al final sin cambiar el orden relativo de los otros valores."],
     ["""
def $f($a):
    sin_ceros = [x for x in $a if x != 0]
    return sin_ceros + [0] * (len($a) - len(sin_ceros))
""", """
def $f($a):
    resultado = []
    ceros = 0
    for x in $a:
        if x == 0:
            ceros += 1
        else:
            resultado.append(x)
    return resultado + [0] * ceros
"""],
     lambda rng, c: lists_of(rng, lo=0, hi=5))

task("list_mode", ["moda", "mas_frecuente", "most_common"], NUMS,
     ["Escribe una función que devuelva el elemento que más se repite en una lista no vacía; si hay empate, el que aparece primero.",
      "Encuentra la moda de una lista: el valor más frecuente (el primero en aparecer si hay empate).",
      "Devuelve el número que aparece más veces en la lista."],
     ["""
def $f($a):
    mejor = $a[0]
    for x in $a:
        if $a.count(x) > $a.count(mejor):
            mejor = x
    return mejor
""", """
def $f($a):
    cuenta = {}
    for x in $a:
        cuenta[x] = cuenta.get(x, 0) + 1
    mejor = $a[0]
    for x in $a:
        if cuenta[x] > cuenta[mejor]:
            mejor = x
    return mejor
"""],
     lambda rng, c: lists_of(rng, lo=0, hi=5, min_len=1))

task("list_median", ["mediana", "median", "valor_central"], NUMS,
     ["Escribe una función que calcule la mediana de una lista no vacía de números.",
      "Devuelve la mediana de una lista: el valor central si la cantidad es impar, o el promedio de los dos centrales si es par.",
      "Calcula el valor de la mediana de una lista de enteros."],
     ["""
def $f($a):
    orden = sorted($a)
    n = len(orden)
    if n % 2 == 1:
        return orden[n // 2]
    return (orden[n // 2 - 1] + orden[n // 2]) / 2
"""],
     lambda rng, c: lists_of(rng, min_len=1), float_out=True)

task("list_missing", ["numero_faltante", "falta", "missing_number"], NUMS,
     ["Escribe una función que reciba una lista con los números del 1 al n excepto uno, desordenados, y devuelva el que falta.",
      "En una lista están todos los enteros de 1 a n menos uno. Encuentra cuál falta.",
      "Devuelve el único número entre 1 y n que no aparece en la lista (la lista tiene n - 1 elementos)."],
     ["""
def $f($a):
    n = len($a) + 1
    return n * (n + 1) // 2 - sum($a)
""", """
def $f($a):
    for i in range(1, len($a) + 2):
        if i not in $a:
            return i
"""],
     lambda rng, c: [(one_missing(rng),) for _ in range(5)])

task("list_once", ["unicos", "aparecen_una_vez", "sin_repetir"], NUMS,
     ["Escribe una función que devuelva los elementos que aparecen exactamente una vez en una lista, en orden.",
      "Devuelve solo los valores de la lista que no se repiten.",
      "Filtra una lista dejando únicamente los elementos que aparecen una sola vez."],
     ["""
def $f($a):
    return [x for x in $a if $a.count(x) == 1]
"""],
     lambda rng, c: lists_of(rng, lo=0, hi=6))

task("list_longest_run", ["racha_mas_larga", "mayor_racha", "longest_run"], NUMS,
     ["Escribe una función que devuelva la longitud de la secuencia más larga de elementos iguales consecutivos en una lista.",
      "Calcula cuántos elementos tiene la racha más larga de valores repetidos seguidos.",
      "Devuelve el largo del bloque más largo de números iguales que aparecen uno detrás de otro (0 si la lista está vacía)."],
     ["""
def $f($a):
    mejor = actual = 0
    for i in range(len($a)):
        if i > 0 and $a[i] == $a[i - 1]:
            actual += 1
        else:
            actual = 1
        mejor = max(mejor, actual)
    return mejor
"""],
     lambda rng, c: lists_of(rng, lo=0, hi=2, max_len=10))

task("list_every_kth", ["cada_k", "saltar", "every_kth"], [["lista", "k"], ["xs", "paso"], ["numeros", "n"]],
     ["Escribe una función que devuelva uno de cada k elementos de una lista, empezando por el primero.",
      "Toma los elementos de una lista saltando de k en k desde la posición 0.",
      "Devuelve los elementos en las posiciones 0, k, 2k, ... de la lista."],
     ["""
def $f($a, $b):
    return $a[::$b]
""", """
def $f($a, $b):
    return [$a[i] for i in range(0, len($a), $b)]
"""],
     lambda rng, c: [(int_list(rng, 0, 9, 0, 10), rng.randint(1, 4)) for _ in range(5)])

task("list_scale", ["multiplicar_lista", "escalar", "scale"], [["lista", "k"], ["xs", "factor"], ["numeros", "n"]],
     ["Escribe una función que multiplique cada elemento de una lista por un número y devuelva la nueva lista.",
      "Devuelve una lista con cada valor multiplicado por el factor dado.",
      "Escala todos los elementos de una lista por k."],
     ["""
def $f($a, $b):
    return [x * $b for x in $a]
""", """
def $f($a, $b):
    resultado = []
    for x in $a:
        resultado.append(x * $b)
    return resultado
"""],
     lambda rng, c: [(int_list(rng), rng.randint(-3, 5)) for _ in range(5)])

task("list_count_value", ["contar", "veces", "ocurrencias", "count_of"], [["lista", "x"], ["xs", "valor"], ["numeros", "objetivo"]],
     ["Escribe una función que cuente cuántas veces aparece un valor en una lista, sin usar count.",
      "Devuelve el número de veces que un elemento está en la lista.",
      "Cuenta las apariciones de un valor dentro de una lista."],
     ["""
def $f($a, $b):
    veces = 0
    for y in $a:
        if y == $b:
            veces += 1
    return veces
""", """
def $f($a, $b):
    return sum(1 for y in $a if y == $b)
"""],
     lambda rng, c: [(int_list(rng, 0, 4), rng.randint(0, 4)) for _ in range(5)])

task("list_pairs_sum", ["pares_que_suman", "parejas_suma", "pairs_with_sum"], [["lista", "objetivo"], ["xs", "total"], ["numeros", "k"]],
     ["Escribe una función que cuente cuántas parejas de posiciones distintas (i < j) de una lista suman un valor dado.",
      "Cuenta los pares de elementos (en posiciones i < j) cuya suma es igual al objetivo.",
      "Devuelve cuántas parejas de números de la lista, sin repetir posiciones, suman exactamente k."],
     ["""
def $f($a, $b):
    total = 0
    for i in range(len($a)):
        for j in range(i + 1, len($a)):
            if $a[i] + $a[j] == $b:
                total += 1
    return total
"""],
     lambda rng, c: [(int_list(rng, 0, 6, 0, 7), rng.randint(2, 9)) for _ in range(5)])

task("range_evens", ["pares_hasta", "numeros_pares", "evens_up_to"], N,
     ["Escribe una función que devuelva una lista con los números pares desde 0 hasta n, incluido si es par.",
      "Genera la lista de enteros pares entre 0 y n (incluidos).",
      "Devuelve todos los pares desde cero hasta n."],
     ["""
def $f($a):
    return [i for i in range(0, $a + 1, 2)]
""", """
def $f($a):
    return list(range(0, $a + 1, 2))
""", """
def $f($a):
    resultado = []
    for i in range($a + 1):
        if i % 2 == 0:
            resultado.append(i)
    return resultado
"""],
     lambda rng, c: [(rng.randint(0, 15),) for _ in range(5)])

task("range_squares", ["cuadrados", "lista_de_cuadrados", "squares"], N,
     ["Escribe una función que devuelva la lista de los cuadrados de 1 a n.",
      "Genera una lista con i * i para cada i desde 1 hasta n.",
      "Devuelve los primeros n cuadrados perfectos, empezando por 1."],
     ["""
def $f($a):
    return [i * i for i in range(1, $a + 1)]
""", """
def $f($a):
    resultado = []
    for i in range(1, $a + 1):
        resultado.append(i ** 2)
    return resultado
"""],
     lambda rng, c: [(rng.randint(0, 10),) for _ in range(5)])

# --- strings -----------------------------------------------------------------

task("str_count_vowels", ["contar_vocales", "cuenta_vocales", "num_vocales", "count_vowels"], TEXT,
     ["Escribe una función que cuente cuántas vocales tiene un texto, sin importar mayúsculas.",
      "Devuelve el número de vocales (a, e, i, o, u) que hay en una cadena.",
      "Cuenta las vocales de una frase, tanto mayúsculas como minúsculas."],
     ["""
def $f($a):
    total = 0
    for c in $a.lower():
        if c in "aeiou":
            total += 1
    return total
""", """
def $f($a):
    return sum(1 for c in $a.lower() if c in "aeiou")
""", """
def $f($a):
    return len([c for c in $a if c in "aeiouAEIOU"])
"""],
     lambda rng, c: [(phrase(rng, 0, 5, caps=True),) for _ in range(5)])

task("str_count_consonants", ["contar_consonantes", "consonantes", "count_consonants"], TEXT,
     ["Escribe una función que cuente las consonantes de un texto (letras que no son vocales).",
      "Devuelve cuántas letras de la cadena no son vocales; los espacios no cuentan.",
      "Cuenta las consonantes que aparecen en una frase."],
     ["""
def $f($a):
    total = 0
    for c in $a.lower():
        if c.isalpha() and c not in "aeiou":
            total += 1
    return total
"""],
     lambda rng, c: [(phrase(rng, 0, 5),) for _ in range(5)])

task("str_count_char", ["contar_letra", "veces_letra", "count_char"], [["texto", "letra"], ["s", "c"], ["cadena", "caracter"]],
     ["Escribe una función que cuente cuántas veces aparece un carácter en un texto, sin usar count.",
      "Devuelve el número de apariciones de una letra en una cadena.",
      "Cuenta las veces que un carácter dado está en una frase."],
     ["""
def $f($a, $b):
    total = 0
    for ch in $a:
        if ch == $b:
            total += 1
    return total
""", """
def $f($a, $b):
    return sum(1 for ch in $a if ch == $b)
"""],
     lambda rng, c: [(phrase(rng, 0, 4), rng.choice("aeiorsnl")) for _ in range(5)])

task("str_count_upper", ["contar_mayusculas", "mayusculas", "count_upper"], TEXT,
     ["Escribe una función que cuente cuántas letras mayúsculas tiene un texto.",
      "Devuelve el número de caracteres en mayúscula de una cadena.",
      "Cuenta las mayúsculas que aparecen en una frase."],
     ["""
def $f($a):
    return sum(1 for c in $a if c.isupper())
""", """
def $f($a):
    total = 0
    for c in $a:
        if "A" <= c <= "Z":
            total += 1
    return total
"""],
     lambda rng, c: [(phrase(rng, 0, 5, caps=True),) for _ in range(5)])

task("str_count_digits", ["contar_digitos", "cuantos_digitos", "count_digits"], TEXT,
     ["Escribe una función que cuente cuántos dígitos hay en una cadena.",
      "Devuelve el número de caracteres de la cadena que son dígitos del 0 al 9.",
      "Cuenta los números (caracteres '0' a '9') que aparecen en un texto."],
     ["""
def $f($a):
    return sum(1 for c in $a if c.isdigit())
""", """
def $f($a):
    total = 0
    for c in $a:
        if c in "0123456789":
            total += 1
    return total
"""],
     lambda rng, c: [(" ".join(rng.choice([word(rng), str(rng.randint(0, 999))]) for _ in range(rng.randint(0, 4))),)
                     for _ in range(5)])

task("str_count_words", ["contar_palabras", "numero_de_palabras", "count_words"], TEXT,
     ["Escribe una función que cuente las palabras de una frase separadas por espacios.",
      "Devuelve cuántas palabras tiene un texto.",
      "Cuenta el número de palabras de una cadena; puede haber espacios de más."],
     ["""
def $f($a):
    return len($a.split())
"""],
     lambda rng, c: [(rng.choice(["", " "]) + phrase(rng, 0, 6).replace(" ", rng.choice([" ", "  "])),) for _ in range(5)])

task("str_reverse", ["invertir_texto", "al_reves", "reverse_string", "voltear_cadena"], TEXT,
     ["Escribe una función que devuelva un texto al revés.",
      "Invierte una cadena de caracteres.",
      "Devuelve la cadena con sus letras en orden inverso."],
     ["""
def $f($a):
    return "".join(reversed($a))
""", """
def $f($a):
    resultado = ""
    for c in $a:
        resultado = c + resultado
    return resultado
"""],
     lambda rng, c: [(phrase(rng, 0, 3, accents=True),) for _ in range(5)])

task("str_reverse_words", ["invertir_palabras", "palabras_al_reves", "reverse_words"], TEXT,
     ["Escribe una función que invierta el orden de las palabras de una frase.",
      "Devuelve la frase con las palabras en orden inverso, separadas por un espacio.",
      "Da la vuelta al orden de las palabras de un texto."],
     ["""
def $f($a):
    return " ".join(reversed($a.split()))
""", """
def $f($a):
    palabras = $a.split()
    palabras.reverse()
    return " ".join(palabras)
"""],
     lambda rng, c: [(phrase(rng, 0, 5),) for _ in range(5)])

task("str_capitalize_words", ["capitalizar", "mayuscula_inicial", "title_case"], TEXT,
     ["Escribe una función que ponga en mayúscula la primera letra de cada palabra de una frase.",
      "Devuelve la frase con cada palabra empezando por mayúscula y el resto igual.",
      "Convierte la inicial de cada palabra en mayúscula; las palabras van separadas por un espacio."],
     ["""
def $f($a):
    return " ".join(p[0].upper() + p[1:] for p in $a.split())
""", """
def $f($a):
    palabras = []
    for p in $a.split():
        palabras.append(p[0].upper() + p[1:])
    return " ".join(palabras)
"""],
     lambda rng, c: [(phrase(rng, 0, 5),) for _ in range(5)])

task("str_remove_vowels", ["quitar_vocales", "sin_vocales", "remove_vowels"], TEXT,
     ["Escribe una función que elimine todas las vocales de un texto.",
      "Devuelve la cadena sin sus vocales, ni mayúsculas ni minúsculas.",
      "Quita las vocales de una frase y devuelve lo que queda."],
     ["""
def $f($a):
    return "".join(c for c in $a if c.lower() not in "aeiou")
""", """
def $f($a):
    resultado = ""
    for c in $a:
        if c not in "aeiouAEIOU":
            resultado += c
    return resultado
"""],
     lambda rng, c: [(phrase(rng, 0, 4, caps=True),) for _ in range(5)])

task("str_remove_spaces", ["quitar_espacios", "sin_espacios", "remove_spaces"], TEXT,
     ["Escribe una función que quite todos los espacios de un texto.",
      "Devuelve la cadena sin ningún espacio.",
      "Elimina los espacios de una frase."],
     ["""
def $f($a):
    return $a.replace(" ", "")
""", """
def $f($a):
    return "".join($a.split(" "))
""", """
def $f($a):
    return "".join(c for c in $a if c != " ")
"""],
     lambda rng, c: [(phrase(rng, 0, 5),) for _ in range(5)])

task("str_replace_char", ["reemplazar_letra", "cambiar_caracter", "replace_char"], [["texto", "viejo", "nuevo"], ["s", "a", "b"], ["cadena", "c1", "c2"]],
     ["Escribe una función que reemplace todas las apariciones de un carácter por otro en un texto, sin usar replace.",
      "Devuelve la cadena cambiando cada aparición de una letra por otra.",
      "Sustituye en un texto un carácter por otro y devuelve el resultado."],
     ["""
def $f($a, $b, $c):
    resultado = ""
    for ch in $a:
        if ch == $b:
            resultado += $c
        else:
            resultado += ch
    return resultado
""", """
def $f($a, $b, $c):
    return "".join($c if ch == $b else ch for ch in $a)
"""],
     lambda rng, c: [(phrase(rng, 0, 3), rng.choice("aeos"), rng.choice("x*-_")) for _ in range(5)])

task("str_palindrome", ["es_palindromo", "palindromo", "is_palindrome"], WORD,
     ["Escribe una función que diga si una palabra es un palíndromo (se lee igual al derecho y al revés).",
      "Devuelve True si la cadena se lee igual de izquierda a derecha que de derecha a izquierda.",
      "Comprueba si un texto es palíndromo, sin tener en cuenta mayúsculas."],
     ["""
def $f($a):
    t = $a.lower()
    return t == "".join(reversed(t))
""", """
def $f($a):
    t = $a.lower()
    i, j = 0, len(t) - 1
    while i < j:
        if t[i] != t[j]:
            return False
        i += 1
        j -= 1
    return True
"""],
     lambda rng, c: [(rng.choice(PALINDROMES).capitalize() if rng.random() < 0.3 else rng.choice(PALINDROMES + WORDS),)
                     for _ in range(6)])

task("str_palindrome_phrase", ["frase_palindroma", "es_palindromo", "palindrome_phrase"], TEXT,
     ["Escribe una función que diga si una frase es palíndroma, ignorando los espacios y las mayúsculas.",
      "Devuelve True si el texto, sin espacios y en minúsculas, se lee igual al revés.",
      "Comprueba si una frase es un palíndromo sin contar los espacios."],
     ["""
def $f($a):
    t = $a.replace(" ", "").lower()
    return t == "".join(reversed(t))
"""],
     lambda rng, c: [(rng.choice(PALINDROME_PHRASES + [phrase(rng, 2, 4)]),) for _ in range(6)])

task("str_longest_word", ["palabra_mas_larga", "mas_larga", "longest_word"], TEXT,
     ["Escribe una función que devuelva la palabra más larga de una frase; si hay empate, la primera.",
      "Encuentra la palabra con más letras de un texto (la primera en caso de empate).",
      "Devuelve la palabra más larga de una frase no vacía."],
     ["""
def $f($a):
    mejor = ""
    for p in $a.split():
        if len(p) > len(mejor):
            mejor = p
    return mejor
""", """
def $f($a):
    return max($a.split(), key=len)
"""],
     lambda rng, c: [(phrase(rng, 1, 6),) for _ in range(5)])

task("str_shortest_word", ["palabra_mas_corta", "mas_corta", "shortest_word"], TEXT,
     ["Escribe una función que devuelva la palabra más corta de una frase; si hay empate, la primera.",
      "Encuentra la palabra con menos letras de un texto no vacío.",
      "Devuelve la palabra más corta de una frase."],
     ["""
def $f($a):
    palabras = $a.split()
    mejor = palabras[0]
    for p in palabras:
        if len(p) < len(mejor):
            mejor = p
    return mejor
""", """
def $f($a):
    return min($a.split(), key=len)
"""],
     lambda rng, c: [(phrase(rng, 1, 6),) for _ in range(5)])

task("str_words_longer", ["palabras_largas", "mas_largas_que", "long_words"], [["texto", "n"], ["frase", "k"], ["s", "minimo"]],
     ["Escribe una función que devuelva las palabras de una frase que tienen más de n letras.",
      "Devuelve la lista de palabras del texto cuya longitud es mayor que k.",
      "Filtra las palabras de una frase dejando solo las que superan cierto largo."],
     ["""
def $f($a, $b):
    return [p for p in $a.split() if len(p) > $b]
"""],
     lambda rng, c: [(phrase(rng, 0, 6), rng.randint(2, 6)) for _ in range(5)])

task("str_acronym", ["acronimo", "iniciales", "acronym"], TEXT,
     ["Escribe una función que forme un acrónimo con la primera letra de cada palabra, en mayúsculas.",
      "Devuelve las iniciales de las palabras de una frase, juntas y en mayúscula.",
      "Construye la sigla de una frase tomando la inicial de cada palabra."],
     ["""
def $f($a):
    return "".join(p[0].upper() for p in $a.split())
""", """
def $f($a):
    resultado = ""
    for p in $a.split():
        resultado += p[0]
    return resultado.upper()
"""],
     lambda rng, c: [(phrase(rng, 0, 5),) for _ in range(5)])

task("str_char_freq", ["frecuencia_letras", "contar_caracteres", "char_count"], TEXT,
     ["Escribe una función que devuelva un diccionario con cuántas veces aparece cada carácter de un texto.",
      "Cuenta la frecuencia de cada carácter de una cadena y devuélvela en un diccionario.",
      "Devuelve un diccionario que asocie cada letra del texto con su número de apariciones."],
     ["""
def $f($a):
    cuenta = {}
    for c in $a:
        cuenta[c] = cuenta.get(c, 0) + 1
    return cuenta
""", """
def $f($a):
    cuenta = {}
    for c in $a:
        if c in cuenta:
            cuenta[c] += 1
        else:
            cuenta[c] = 1
    return cuenta
"""],
     lambda rng, c: [(word(rng) if rng.random() < 0.7 else "",) for _ in range(4)])

task("str_word_freq", ["frecuencia_palabras", "contar_cada_palabra", "word_count"], TEXT,
     ["Escribe una función que cuente cuántas veces aparece cada palabra de una frase y lo devuelva en un diccionario.",
      "Devuelve un diccionario con la frecuencia de cada palabra de un texto.",
      "Cuenta las apariciones de cada palabra de una cadena."],
     ["""
def $f($a):
    cuenta = {}
    for p in $a.split():
        cuenta[p] = cuenta.get(p, 0) + 1
    return cuenta
"""],
     lambda rng, c: [(" ".join(rng.choice(WORDS[:8]) for _ in range(rng.randint(0, 7))),) for _ in range(5)])

task("str_most_common_char", ["letra_mas_comun", "caracter_mas_frecuente", "most_common_char"], TEXT,
     ["Escribe una función que devuelva el carácter que más se repite en un texto no vacío; si hay empate, el que aparece primero.",
      "Encuentra la letra más frecuente de una cadena (la primera en caso de empate).",
      "Devuelve el carácter con más apariciones en una palabra."],
     ["""
def $f($a):
    mejor = $a[0]
    for c in $a:
        if $a.count(c) > $a.count(mejor):
            mejor = c
    return mejor
"""],
     lambda rng, c: [(word(rng),) for _ in range(5)])

task("str_first_unique", ["primer_no_repetido", "primera_unica", "first_unique"], TEXT,
     ["Escribe una función que devuelva el primer carácter de un texto que no se repite, o None si todos se repiten.",
      "Encuentra la primera letra que aparece una sola vez en la cadena. Si no hay, devuelve None.",
      "Devuelve el primer carácter único de una palabra, o None."],
     ["""
def $f($a):
    for c in $a:
        if $a.count(c) == 1:
            return c
    return None
"""],
     lambda rng, c: [(rng.choice([word(rng), word(rng) + word(rng), "aabb", "abab"]),) for _ in range(5)])

task("str_anagram", ["son_anagramas", "es_anagrama", "is_anagram"], [["a", "b"], ["palabra1", "palabra2"], ["s", "t"]],
     ["Escribe una función que diga si dos palabras son anagramas (tienen las mismas letras en otro orden).",
      "Devuelve True si las dos cadenas tienen exactamente las mismas letras con la misma frecuencia.",
      "Comprueba si una palabra se puede formar reordenando las letras de otra."],
     ["""
def $f($a, $b):
    return sorted($a) == sorted($b)
""", """
def $f($a, $b):
    if len($a) != len($b):
        return False
    for c in $a:
        if $a.count(c) != $b.count(c):
            return False
    return True
"""],
     lambda rng, c: [maybe_anagram(rng) for _ in range(6)])

task("str_caesar", ["cifrado_cesar", "cesar", "caesar"], [["texto", "k"], ["s", "desplazamiento"], ["mensaje", "n"]],
     ["Escribe una función que cifre un texto en minúsculas con el cifrado César: cada letra avanza k posiciones en el alfabeto inglés, volviendo a la 'a' después de la 'z'; los espacios no cambian.",
      "Aplica el cifrado César a una cadena de letras minúsculas y espacios, desplazando cada letra k lugares (con vuelta al principio del alfabeto).",
      "Desplaza cada letra minúscula de un mensaje k posiciones hacia adelante en el abecedario de 26 letras y deja igual lo demás."],
     ["""
def $f($a, $b):
    resultado = ""
    for c in $a:
        if "a" <= c <= "z":
            resultado += chr((ord(c) - ord("a") + $b) % 26 + ord("a"))
        else:
            resultado += c
    return resultado
"""],
     lambda rng, c: [(phrase(rng, 0, 3), rng.randint(1, 25)) for _ in range(5)])

task("str_alternate_case", ["alternar_mayusculas", "mayus_minus", "alternate_case"], TEXT,
     ["Escribe una función que devuelva un texto con las letras alternando mayúscula y minúscula, empezando por mayúscula en la posición 0.",
      "Pon en mayúscula los caracteres en posiciones pares y en minúscula los de posiciones impares.",
      "Devuelve la cadena alternando mayúsculas (índices pares) y minúsculas (índices impares)."],
     ["""
def $f($a):
    resultado = ""
    for i, c in enumerate($a):
        if i % 2 == 0:
            resultado += c.upper()
        else:
            resultado += c.lower()
    return resultado
""", """
def $f($a):
    return "".join(c.upper() if i % 2 == 0 else c.lower() for i, c in enumerate($a))
"""],
     lambda rng, c: [(word(rng),) for _ in range(5)])

task("str_double_chars", ["duplicar_letras", "doble", "double_chars"], TEXT,
     ["Escribe una función que repita dos veces cada carácter de un texto.",
      "Devuelve la cadena con cada letra duplicada: 'ab' se convierte en 'aabb'.",
      "Duplica cada carácter de una palabra."],
     ["""
def $f($a):
    return "".join(c * 2 for c in $a)
""", """
def $f($a):
    resultado = ""
    for c in $a:
        resultado += c + c
    return resultado
"""],
     lambda rng, c: [(word(rng) if rng.random() < 0.8 else "",) for _ in range(5)])

task("str_dedupe_chars", ["quitar_letras_repetidas", "letras_unicas", "dedupe_chars"], TEXT,
     ["Escribe una función que elimine los caracteres repetidos de un texto, dejando solo la primera aparición de cada uno.",
      "Devuelve la cadena sin caracteres repetidos, conservando el orden de su primera aparición.",
      "Quita de una palabra las letras que ya aparecieron antes."],
     ["""
def $f($a):
    resultado = ""
    for c in $a:
        if c not in resultado:
            resultado += c
    return resultado
"""],
     lambda rng, c: [(word(rng),) for _ in range(5)])

task("str_compress", ["comprimir", "compresion", "run_length"], TEXT,
     ["Escribe una función que comprima un texto contando las letras repetidas seguidas: 'aaab' se convierte en 'a3b1'.",
      "Devuelve la codificación por longitud de racha de una cadena: cada letra seguida del número de veces que se repite de forma consecutiva.",
      "Comprime una palabra escribiendo cada carácter y cuántas veces aparece seguido."],
     ["""
def $f($a):
    resultado = ""
    i = 0
    while i < len($a):
        j = i
        while j < len($a) and $a[j] == $a[i]:
            j += 1
        resultado += $a[i] + str(j - i)
        i = j
    return resultado
"""],
     lambda rng, c: [("".join(rng.choice("ab") * rng.randint(1, 3) for _ in range(rng.randint(0, 4))),) for _ in range(5)])

task("str_is_digits", ["solo_digitos", "es_numero", "all_digits"], TEXT,
     ["Escribe una función que diga si una cadena no vacía está formada solo por dígitos.",
      "Devuelve True si todos los caracteres del texto son números del 0 al 9 y el texto no está vacío.",
      "Comprueba si una cadena representa un entero sin signo."],
     ["""
def $f($a):
    if not $a:
        return False
    for c in $a:
        if c not in "0123456789":
            return False
    return True
""", """
def $f($a):
    return len($a) > 0 and all(c.isdigit() for c in $a)
"""],
     lambda rng, c: [(rng.choice([str(rng.randint(0, 99999)), word(rng), "", "12a", "3 4"]),) for _ in range(6)])

task("str_sum_digits", ["sumar_digitos_texto", "suma_cifras", "sum_digit_chars"], TEXT,
     ["Escribe una función que sume todos los dígitos que aparecen en un texto.",
      "Devuelve la suma de los caracteres numéricos de una cadena (cada dígito por separado).",
      "Suma los dígitos que hay dentro de una cadena, ignorando el resto de caracteres."],
     ["""
def $f($a):
    return sum(int(c) for c in $a if c.isdigit())
""", """
def $f($a):
    total = 0
    for c in $a:
        if c in "0123456789":
            total += int(c)
    return total
"""],
     lambda rng, c: [(" ".join(rng.choice([word(rng), str(rng.randint(0, 999))]) for _ in range(rng.randint(0, 4))),)
                     for _ in range(5)])

task("str_csv_ints", ["numeros_desde_texto", "parsear_enteros", "parse_ints"], TEXT,
     ["Escribe una función que reciba un texto con enteros separados por comas y devuelva la lista de números.",
      "Convierte una cadena como '3,10,7' en la lista de enteros [3, 10, 7].",
      "Separa por comas una cadena de números y devuélvelos como enteros."],
     ["""
def $f($a):
    return [int(x) for x in $a.split(",")]
""", """
def $f($a):
    resultado = []
    for parte in $a.split(","):
        resultado.append(int(parte))
    return resultado
"""],
     lambda rng, c: [(",".join(str(x) for x in int_list(rng, -5, 99, 1, 6)),) for _ in range(5)])

task("str_mask", ["enmascarar", "ocultar", "mask"], TEXT,
     ["Escribe una función que oculte con '*' todos los caracteres de un texto menos los últimos cuatro.",
      "Devuelve la cadena con asteriscos en lugar de cada carácter, salvo los 4 últimos.",
      "Enmascara un número de tarjeta: deja visibles solo los cuatro caracteres finales."],
     ["""
def $f($a):
    if len($a) <= 4:
        return $a
    return "*" * (len($a) - 4) + $a[-4:]
"""],
     lambda rng, c: [("".join(rng.choice("0123456789") for _ in range(rng.randint(0, 16))),) for _ in range(5)])

task("str_pad_zeros", ["rellenar_ceros", "con_ceros", "pad_zeros"], [["texto", "ancho"], ["s", "n"], ["numero", "largo"]],
     ["Escribe una función que agregue ceros a la izquierda de un texto hasta que tenga el ancho pedido (sin usar zfill).",
      "Rellena una cadena con '0' por la izquierda hasta completar n caracteres; si ya es más larga, déjala igual.",
      "Devuelve el texto con ceros delante hasta llegar al largo indicado."],
     ["""
def $f($a, $b):
    while len($a) < $b:
        $a = "0" + $a
    return $a
""", """
def $f($a, $b):
    return "0" * ($b - len($a)) + $a
"""],
     lambda rng, c: [(str(rng.randint(0, 9999)), rng.randint(1, 7)) for _ in range(5)])

task("str_snake", ["a_snake_case", "snake", "to_snake_case"], TEXT,
     ["Escribe una función que convierta una frase a snake_case: todo en minúsculas y con guiones bajos entre palabras.",
      "Devuelve el texto en minúsculas con las palabras unidas por '_'.",
      "Pasa una frase a formato snake_case."],
     ["""
def $f($a):
    return "_".join($a.lower().split())
"""],
     lambda rng, c: [(phrase(rng, 1, 4, caps=True),) for _ in range(5)])

task("str_camel", ["a_camel_case", "camel", "to_camel_case"], TEXT,
     ["Escribe una función que convierta una frase en camelCase: la primera palabra en minúsculas y las demás con inicial mayúscula, todo junto.",
      "Devuelve la frase en formato camelCase.",
      "Une las palabras de un texto en camelCase."],
     ["""
def $f($a):
    palabras = $a.lower().split()
    if not palabras:
        return ""
    return palabras[0] + "".join(p[0].upper() + p[1:] for p in palabras[1:])
"""],
     lambda rng, c: [(phrase(rng, 0, 4),) for _ in range(5)])

task("str_starts_with", ["empiezan_con", "palabras_con_inicial", "starts_with"], [["palabras", "letra"], ["lista", "c"], ["words", "inicial"]],
     ["Escribe una función que devuelva las palabras de una lista que empiezan por una letra dada.",
      "Filtra una lista de palabras dejando las que comienzan con cierto carácter.",
      "Devuelve las palabras cuya primera letra es la indicada."],
     ["""
def $f($a, $b):
    return [p for p in $a if p.startswith($b)]
""", """
def $f($a, $b):
    resultado = []
    for p in $a:
        if p and p[0] == $b:
            resultado.append(p)
    return resultado
"""],
     lambda rng, c: [(word_list(rng), rng.choice("cpmslt")) for _ in range(5)])

task("str_join_dash", ["unir_con_guiones", "juntar", "join_words"], WLIST,
     ["Escribe una función que una una lista de palabras en un solo texto separado por guiones.",
      "Devuelve las palabras de la lista unidas con '-'.",
      "Junta una lista de cadenas usando un guion como separador."],
     ["""
def $f($a):
    return "-".join($a)
""", """
def $f($a):
    resultado = ""
    for i, p in enumerate($a):
        if i > 0:
            resultado += "-"
        resultado += p
    return resultado
"""],
     lambda rng, c: [(word_list(rng),) for _ in range(5)])

task("str_lengths", ["longitudes", "largo_de_cada_palabra", "word_lengths"], WLIST,
     ["Escribe una función que devuelva la longitud de cada palabra de una lista.",
      "Devuelve una lista con el número de letras de cada palabra.",
      "Calcula el largo de cada cadena de una lista."],
     ["""
def $f($a):
    return [len(p) for p in $a]
""", """
def $f($a):
    return list(map(len, $a))
"""],
     lambda rng, c: [(word_list(rng),) for _ in range(5)])

task("str_sort_by_length", ["ordenar_por_largo", "ordenar_palabras", "sort_by_length"], WLIST,
     ["Escribe una función que ordene una lista de palabras de la más corta a la más larga; las de igual largo, en orden alfabético.",
      "Devuelve las palabras ordenadas por longitud ascendente y, a igual longitud, alfabéticamente.",
      "Ordena una lista de cadenas por su número de letras, desempatando por orden alfabético."],
     # by (length, word): MicroPython's sort is not stable, so ties need a rule
     ["""
def $f($a):
    return sorted($a, key=lambda p: (len(p), p))
""", """
def $f($a):
    resultado = list($a)
    resultado.sort(key=lambda p: (len(p), p))
    return resultado
"""],
     lambda rng, c: [(word_list(rng),) for _ in range(5)])

task("fmt_greeting", ["saludar", "saludo", "greet"], [["nombre"], ["persona"], ["name"]],
     ["Escribe una función que reciba un nombre y devuelva el saludo 'Hola, <nombre>!'.",
      "Devuelve la cadena 'Hola, ' seguida del nombre y un signo de exclamación.",
      "Construye un saludo con el formato 'Hola, Ana!'."],
     ["""
def $f($a):
    return f"Hola, {$a}!"
""", """
def $f($a):
    return "Hola, " + $a + "!"
"""],
     lambda rng, c: [(rng.choice(["Ana", "Luis", "Marta", "Pedro", "Sofía", "Juan", "Lucía", "Diego"]),) for _ in range(3)])

task("fmt_time", ["formato_hora", "minutos_a_horas", "format_time"], [["minutos"], ["m"], ["total"]],
     ["Escribe una función que convierta una cantidad de minutos en un texto 'H:MM', con los minutos siempre en dos cifras.",
      "Dado un número de minutos, devuelve las horas y los minutos en formato 'h:mm'.",
      "Formatea una duración en minutos como horas y minutos separados por dos puntos, por ejemplo 75 -> '1:15'."],
     ["""
def $f($a):
    horas = $a // 60
    resto = $a % 60
    if resto < 10:
        return str(horas) + ":0" + str(resto)
    return str(horas) + ":" + str(resto)
""", """
def $f($a):
    return "%d:%02d" % ($a // 60, $a % 60)
"""],
     lambda rng, c: [(rng.randint(0, 600),) for _ in range(5)])

# --- numbers -----------------------------------------------------------------

task("num_sum_digits", ["suma_digitos", "sumar_cifras", "sum_digits"], N,
     ["Escribe una función que devuelva la suma de las cifras de un entero no negativo.",
      "Suma los dígitos de un número natural.",
      "Calcula la suma de los dígitos de n (n >= 0)."],
     ["""
def $f($a):
    total = 0
    while $a > 0:
        total += $a % 10
        $a //= 10
    return total
""", """
def $f($a):
    return sum(int(d) for d in str($a))
"""],
     lambda rng, c: [(rng.choice([0, rng.randint(1, 9), rng.randint(10, 99999)]),) for _ in range(5)])

task("num_count_digits", ["contar_cifras", "numero_de_digitos", "count_digits"], N,
     ["Escribe una función que cuente cuántas cifras tiene un entero no negativo.",
      "Devuelve el número de dígitos de n (el 0 tiene una cifra).",
      "Calcula cuántos dígitos tiene un número natural."],
     ["""
def $f($a):
    return len(str($a))
""", """
def $f($a):
    cifras = 1
    while $a >= 10:
        $a //= 10
        cifras += 1
    return cifras
"""],
     lambda rng, c: [(rng.choice([0, rng.randint(1, 9), rng.randint(10, 9999999)]),) for _ in range(5)])

task("num_reverse", ["invertir_numero", "numero_al_reves", "reverse_number"], N,
     ["Escribe una función que invierta las cifras de un entero no negativo: 123 se convierte en 321.",
      "Devuelve el número que resulta de leer las cifras de n al revés.",
      "Da la vuelta a los dígitos de un número natural."],
     ["""
def $f($a):
    resultado = 0
    while $a > 0:
        resultado = resultado * 10 + $a % 10
        $a //= 10
    return resultado
""", """
def $f($a):
    return int("".join(reversed(str($a))))
"""],
     lambda rng, c: [(rng.randint(0, 99999),) for _ in range(5)])

task("num_palindrome", ["es_capicua", "capicua", "is_palindrome_number"], N,
     ["Escribe una función que diga si un entero no negativo es capicúa (se lee igual al revés).",
      "Devuelve True si las cifras de n forman un palíndromo.",
      "Comprueba si un número natural es capicúa."],
     ["""
def $f($a):
    t = str($a)
    return t == "".join(reversed(t))
""", """
def $f($a):
    original = $a
    invertido = 0
    while $a > 0:
        invertido = invertido * 10 + $a % 10
        $a //= 10
    return invertido == original
"""],
     lambda rng, c: [(rng.choice([rng.randint(0, 9999), int(str(rng.randint(1, 99)) + str(rng.randint(1, 99))[::-1])]),)
                     for _ in range(6)])

task("num_is_prime", ["es_primo", "primo", "is_prime"], N,
     ["Escribe una función que diga si un número entero es primo.",
      "Devuelve True si n es primo y False en otro caso (los menores que 2 no son primos).",
      "Comprueba si un número tiene exactamente dos divisores positivos."],
     ["""
def $f($a):
    if $a < 2:
        return False
    i = 2
    while i * i <= $a:
        if $a % i == 0:
            return False
        i += 1
    return True
""", """
def $f($a):
    if $a < 2:
        return False
    for i in range(2, $a):
        if $a % i == 0:
            return False
    return True
"""],
     lambda rng, c: [(rng.randint(-2, 120),) for _ in range(6)])

task("num_primes_up_to", ["primos_hasta", "lista_primos", "primes_up_to"], N,
     ["Escribe una función que devuelva la lista de números primos menores o iguales que n.",
      "Genera todos los primos desde 2 hasta n.",
      "Devuelve los primos que no superan n, en orden."],
     ["""
def $f($a):
    primos = []
    for k in range(2, $a + 1):
        es_primo = True
        for p in primos:
            if p * p > k:
                break
            if k % p == 0:
                es_primo = False
                break
        if es_primo:
            primos.append(k)
    return primos
""", """
def $f($a):
    if $a < 2:
        return []
    criba = [True] * ($a + 1)
    criba[0] = criba[1] = False
    for i in range(2, $a + 1):
        if criba[i]:
            for j in range(i * i, $a + 1, i):
                criba[j] = False
    return [i for i in range($a + 1) if criba[i]]
"""],
     lambda rng, c: [(rng.randint(0, 60),) for _ in range(5)])

task("num_factorial", ["factorial", "fact"], N,
     ["Escribe una función que calcule el factorial de un entero no negativo.",
      "Devuelve n!, el producto de los enteros de 1 a n (0! = 1).",
      "Calcula el factorial de n."],
     ["""
def $f($a):
    resultado = 1
    for i in range(2, $a + 1):
        resultado *= i
    return resultado
""", """
def $f($a):
    if $a <= 1:
        return 1
    return $a * $f($a - 1)
"""],
     lambda rng, c: [(rng.randint(0, 15),) for _ in range(5)])

task("num_fibonacci", ["fibonacci", "fib"], N,
     ["Escribe una función que devuelva el n-ésimo número de Fibonacci, con fib(0) = 0 y fib(1) = 1.",
      "Calcula el término n de la sucesión de Fibonacci (0, 1, 1, 2, 3, 5, ...).",
      "Devuelve el número de Fibonacci en la posición n, empezando por 0."],
     ["""
def $f($a):
    a, b = 0, 1
    for _ in range($a):
        a, b = b, a + b
    return a
""", """
def $f($a):
    if $a < 2:
        return $a
    previo, actual = 0, 1
    for _ in range($a - 1):
        previo, actual = actual, previo + actual
    return actual
"""],
     lambda rng, c: [(rng.randint(0, 40),) for _ in range(5)])

task("num_fib_list", ["lista_fibonacci", "primeros_fibonacci", "fib_list"], N,
     ["Escribe una función que devuelva una lista con los primeros n números de Fibonacci, empezando por 0 y 1.",
      "Genera los n primeros términos de la sucesión de Fibonacci.",
      "Devuelve [0, 1, 1, 2, ...] con n elementos."],
     ["""
def $f($a):
    resultado = []
    a, b = 0, 1
    for _ in range($a):
        resultado.append(a)
        a, b = b, a + b
    return resultado
"""],
     lambda rng, c: [(rng.randint(0, 15),) for _ in range(5)])

task("num_gcd", ["mcd", "maximo_comun_divisor", "gcd"], [["a", "b"], ["x", "y"], ["m", "n"]],
     ["Escribe una función que calcule el máximo común divisor de dos enteros positivos con el algoritmo de Euclides.",
      "Devuelve el MCD de dos números naturales.",
      "Calcula el mayor número que divide a la vez a a y a b."],
     ["""
def $f($a, $b):
    while $b != 0:
        $a, $b = $b, $a % $b
    return $a
""", """
def $f($a, $b):
    if $b == 0:
        return $a
    return $f($b, $a % $b)
"""],
     lambda rng, c: [(rng.randint(1, 200), rng.randint(1, 200)) for _ in range(5)])

task("num_lcm", ["mcm", "minimo_comun_multiplo", "lcm"], [["a", "b"], ["x", "y"], ["m", "n"]],
     ["Escribe una función que calcule el mínimo común múltiplo de dos enteros positivos.",
      "Devuelve el MCM de dos números naturales.",
      "Calcula el menor número positivo que es múltiplo de a y de b."],
     ["""
def $f($a, $b):
    p, q = $a, $b
    while q:
        p, q = q, p % q
    return $a * $b // p
""", """
def $f($a, $b):
    m = max($a, $b)
    while m % $a != 0 or m % $b != 0:
        m += 1
    return m
"""],
     lambda rng, c: [(rng.randint(1, 30), rng.randint(1, 30)) for _ in range(5)])

task("num_divisors", ["divisores", "lista_divisores", "divisors"], N,
     ["Escribe una función que devuelva la lista ordenada de los divisores positivos de un entero positivo.",
      "Devuelve todos los números que dividen a n sin resto, de menor a mayor.",
      "Calcula los divisores de n."],
     ["""
def $f($a):
    return [d for d in range(1, $a + 1) if $a % d == 0]
""", """
def $f($a):
    resultado = []
    for d in range(1, $a + 1):
        if $a % d == 0:
            resultado.append(d)
    return resultado
"""],
     lambda rng, c: [(rng.randint(1, 100),) for _ in range(5)])

task("num_perfect", ["es_perfecto", "perfecto", "is_perfect"], N,
     ["Escribe una función que diga si un número es perfecto: igual a la suma de sus divisores propios.",
      "Devuelve True si n es la suma de sus divisores positivos menores que n (y n > 0).",
      "Comprueba si un entero positivo es un número perfecto, como 6 o 28."],
     ["""
def $f($a):
    if $a < 2:
        return False
    return sum(d for d in range(1, $a) if $a % d == 0) == $a
"""],
     lambda rng, c: [(rng.choice([6, 28, 496, rng.randint(1, 500)]),) for _ in range(6)])

task("num_power_of_two", ["es_potencia_de_dos", "potencia_de_2", "is_power_of_two"], N,
     ["Escribe una función que diga si un entero es una potencia de dos (1, 2, 4, 8, ...).",
      "Devuelve True si n es 2 elevado a algún exponente natural.",
      "Comprueba si un número es potencia de 2."],
     ["""
def $f($a):
    if $a < 1:
        return False
    while $a % 2 == 0:
        $a //= 2
    return $a == 1
""", """
def $f($a):
    return $a > 0 and $a & ($a - 1) == 0
"""],
     lambda rng, c: [(rng.choice([2 ** rng.randint(0, 12), rng.randint(-3, 1000)]),) for _ in range(6)])

task("num_count_bits", ["contar_unos", "bits_en_uno", "count_bits"], N,
     ["Escribe una función que cuente cuántos unos tiene la representación binaria de un entero no negativo.",
      "Devuelve el número de bits a 1 de n.",
      "Cuenta los 1 que aparecen al escribir n en binario."],
     ["""
def $f($a):
    return bin($a).count("1")
""", """
def $f($a):
    total = 0
    while $a:
        total += $a & 1
        $a >>= 1
    return total
"""],
     lambda rng, c: [(rng.randint(0, 5000),) for _ in range(5)])

task("num_to_binary", ["a_binario", "binario", "to_binary"], N,
     ["Escribe una función que devuelva la representación binaria de un entero no negativo como texto, sin usar bin.",
      "Convierte un número natural a una cadena con sus dígitos en base 2.",
      "Devuelve el texto en binario de n (el 0 es '0')."],
     ["""
def $f($a):
    if $a == 0:
        return "0"
    digitos = ""
    while $a > 0:
        digitos = str($a % 2) + digitos
        $a //= 2
    return digitos
"""],
     lambda rng, c: [(rng.randint(0, 300),) for _ in range(5)])

task("num_from_binary", ["de_binario", "binario_a_decimal", "from_binary"], TEXT,
     ["Escribe una función que convierta un texto con un número en binario a su valor entero, sin usar int con base.",
      "Devuelve el valor decimal de una cadena de ceros y unos.",
      "Convierte de base 2 a base 10 un número dado como texto."],
     ["""
def $f($a):
    valor = 0
    for c in $a:
        valor = valor * 2 + int(c)
    return valor
""", """
def $f($a):
    valor = 0
    for i, c in enumerate(reversed($a)):
        if c == "1":
            valor += 2 ** i
    return valor
"""],
     lambda rng, c: [(bin(rng.randint(0, 300))[2:],) for _ in range(5)])

task("num_collatz", ["pasos_collatz", "collatz", "collatz_steps"], N,
     ["Escribe una función que cuente los pasos de la sucesión de Collatz hasta llegar a 1: si n es par se divide entre 2, si es impar se convierte en 3n + 1.",
      "Devuelve cuántas veces hay que aplicar la regla de Collatz a un entero positivo para llegar a 1.",
      "Calcula el número de pasos que tarda n en llegar a 1 con la conjetura de Collatz."],
     ["""
def $f($a):
    pasos = 0
    while $a != 1:
        if $a % 2 == 0:
            $a //= 2
        else:
            $a = 3 * $a + 1
        pasos += 1
    return pasos
"""],
     lambda rng, c: [(rng.randint(1, 60),) for _ in range(5)])

task("num_triangular", ["triangular", "suma_hasta", "sum_to_n"], N,
     ["Escribe una función que devuelva la suma de los enteros de 1 a n.",
      "Calcula 1 + 2 + ... + n para un entero no negativo n.",
      "Devuelve el n-ésimo número triangular."],
     ["""
def $f($a):
    return $a * ($a + 1) // 2
""", """
def $f($a):
    total = 0
    for i in range(1, $a + 1):
        total += i
    return total
""", """
def $f($a):
    return sum(range(1, $a + 1))
"""],
     lambda rng, c: [(rng.randint(0, 100),) for _ in range(5)])

task("num_sum_squares", ["suma_de_cuadrados", "sum_squares"], N,
     ["Escribe una función que devuelva la suma de los cuadrados de los enteros de 1 a n.",
      "Calcula 1² + 2² + ... + n².",
      "Suma los cuadrados de los números del 1 al n."],
     ["""
def $f($a):
    return sum(i * i for i in range(1, $a + 1))
""", """
def $f($a):
    total = 0
    for i in range(1, $a + 1):
        total += i ** 2
    return total
"""],
     lambda rng, c: [(rng.randint(0, 30),) for _ in range(5)])

task("num_armstrong", ["es_armstrong", "narcisista", "is_armstrong"], N,
     ["Escribe una función que diga si un número es de Armstrong: igual a la suma de sus cifras elevadas al número de cifras.",
      "Devuelve True si n es un número narcisista, como 153 = 1³ + 5³ + 3³.",
      "Comprueba si la suma de cada dígito elevado a la cantidad de dígitos da el mismo número."],
     ["""
def $f($a):
    cifras = str($a)
    return sum(int(d) ** len(cifras) for d in cifras) == $a
"""],
     lambda rng, c: [(rng.choice([153, 370, 371, 407, 9474, rng.randint(0, 9999)]),) for _ in range(6)])

task("num_digital_root", ["raiz_digital", "reducir_digitos", "digital_root"], N,
     ["Escribe una función que sume las cifras de un número repetidamente hasta que quede una sola cifra.",
      "Devuelve la raíz digital de un entero no negativo.",
      "Reduce n sumando sus dígitos una y otra vez hasta obtener un número de una cifra."],
     ["""
def $f($a):
    while $a >= 10:
        $a = sum(int(d) for d in str($a))
    return $a
"""],
     lambda rng, c: [(rng.randint(0, 999999),) for _ in range(5)])

task("num_digits_list", ["lista_de_digitos", "digitos", "digits"], N,
     ["Escribe una función que devuelva la lista de cifras de un entero no negativo, de izquierda a derecha.",
      "Convierte un número natural en la lista de sus dígitos.",
      "Devuelve los dígitos de n como lista de enteros."],
     ["""
def $f($a):
    return [int(d) for d in str($a)]
"""],
     lambda rng, c: [(rng.randint(0, 99999),) for _ in range(5)])

task("num_multiples", ["multiplos", "multiplos_hasta", "multiples"], [["k", "n"], ["base", "limite"], ["m", "tope"]],
     ["Escribe una función que devuelva los múltiplos positivos de k menores o iguales que n.",
      "Genera la lista de múltiplos de un número hasta un límite, incluido.",
      "Devuelve k, 2k, 3k, ... sin pasar de n."],
     ["""
def $f($a, $b):
    return list(range($a, $b + 1, $a))
""", """
def $f($a, $b):
    return [i for i in range(1, $b + 1) if i % $a == 0]
"""],
     lambda rng, c: [(rng.randint(1, 9), rng.randint(0, 60)) for _ in range(5)])

task("num_power", ["potencia", "elevar", "power"], [["base", "exponente"], ["a", "n"], ["x", "k"]],
     ["Escribe una función que calcule una potencia con exponente natural usando un bucle, sin el operador **.",
      "Devuelve base elevado a exponente (exponente >= 0) multiplicando en un bucle.",
      "Calcula a^n con multiplicaciones sucesivas."],
     ["""
def $f($a, $b):
    resultado = 1
    for _ in range($b):
        resultado *= $a
    return resultado
"""],
     lambda rng, c: [(rng.randint(-5, 9), rng.randint(0, 8)) for _ in range(5)])

task("num_isqrt", ["raiz_entera", "isqrt", "raiz_cuadrada_entera"], N,
     ["Escribe una función que devuelva la raíz cuadrada entera de un número natural (la parte entera de su raíz).",
      "Devuelve el mayor entero r tal que r * r <= n.",
      "Calcula la parte entera de la raíz cuadrada de n sin usar math."],
     ["""
def $f($a):
    r = 0
    while (r + 1) * (r + 1) <= $a:
        r += 1
    return r
"""],
     lambda rng, c: [(rng.randint(0, 2000),) for _ in range(5)])

task("num_fizzbuzz", ["fizzbuzz", "fizz_buzz"], N,
     ["Escribe una función que devuelva 'FizzBuzz' si n es múltiplo de 3 y de 5, 'Fizz' si solo de 3, 'Buzz' si solo de 5, y el número como texto en otro caso.",
      "Implementa FizzBuzz para un solo número: devuelve 'Fizz', 'Buzz', 'FizzBuzz' o str(n).",
      "Devuelve la palabra de FizzBuzz que corresponde a n."],
     ["""
def $f($a):
    if $a % 15 == 0:
        return "FizzBuzz"
    if $a % 3 == 0:
        return "Fizz"
    if $a % 5 == 0:
        return "Buzz"
    return str($a)
""", """
def $f($a):
    texto = ""
    if $a % 3 == 0:
        texto += "Fizz"
    if $a % 5 == 0:
        texto += "Buzz"
    return texto or str($a)
"""],
     lambda rng, c: [(rng.choice([15, 30, 3, 9, 5, 10, rng.randint(1, 100)]),) for _ in range(6)])

task("num_max3", ["mayor_de_tres", "maximo_tres", "max_of_three"], [["a", "b", "c"], ["x", "y", "z"]],
     ["Escribe una función que devuelva el mayor de tres números sin usar max.",
      "Devuelve el valor más grande entre tres enteros.",
      "Compara tres números y devuelve el mayor."],
     ["""
def $f($a, $b, $c):
    mayor = $a
    if $b > mayor:
        mayor = $b
    if $c > mayor:
        mayor = $c
    return mayor
""", """
def $f($a, $b, $c):
    if $a >= $b and $a >= $c:
        return $a
    if $b >= $c:
        return $b
    return $c
"""],
     lambda rng, c: [(rng.randint(-9, 9), rng.randint(-9, 9), rng.randint(-9, 9)) for _ in range(5)])

task("num_sign", ["signo", "sign"], N,
     ["Escribe una función que devuelva 1 si un número es positivo, -1 si es negativo y 0 si es cero.",
      "Devuelve el signo de n como -1, 0 o 1.",
      "Indica con 1, -1 o 0 si un número es positivo, negativo o cero."],
     ["""
def $f($a):
    if $a > 0:
        return 1
    if $a < 0:
        return -1
    return 0
""", """
def $f($a):
    return ($a > 0) - ($a < 0)
"""],
     lambda rng, c: [(rng.randint(-5, 5),) for _ in range(5)])

task("num_clamp", ["limitar", "acotar", "clamp"], [["x", "minimo", "maximo"], ["n", "lo", "hi"], ["valor", "a", "b"]],
     ["Escribe una función que limite un número a un intervalo: si es menor que el mínimo devuelve el mínimo, si es mayor que el máximo devuelve el máximo.",
      "Devuelve el valor acotado entre un mínimo y un máximo.",
      "Ajusta un número para que quede dentro del rango [mínimo, máximo]."],
     ["""
def $f($a, $b, $c):
    if $a < $b:
        return $b
    if $a > $c:
        return $c
    return $a
""", """
def $f($a, $b, $c):
    return max($b, min($a, $c))
"""],
     lambda rng, c: [(rng.randint(-10, 20), rng.randint(-5, 2), rng.randint(5, 12)) for _ in range(5)])

task("num_leap_year", ["es_bisiesto", "bisiesto", "is_leap_year"], [["anio"], ["year"], ["a"]],
     ["Escribe una función que diga si un año es bisiesto: divisible entre 4, salvo los divisibles entre 100 que no lo son entre 400.",
      "Devuelve True si el año es bisiesto según el calendario gregoriano.",
      "Comprueba si un año tiene 366 días."],
     ["""
def $f($a):
    return $a % 4 == 0 and ($a % 100 != 0 or $a % 400 == 0)
""", """
def $f($a):
    if $a % 400 == 0:
        return True
    if $a % 100 == 0:
        return False
    return $a % 4 == 0
"""],
     lambda rng, c: [(rng.choice([1900, 2000, 2024, 2023, rng.randint(1800, 2100)]),) for _ in range(6)])

task("num_days_in_month", ["dias_del_mes", "dias_mes", "days_in_month"], [["mes"], ["m"], ["month"]],
     ["Escribe una función que devuelva cuántos días tiene un mes (1 a 12) de un año no bisiesto.",
      "Devuelve el número de días del mes indicado, con febrero de 28 días.",
      "Dado el número de un mes, devuelve sus días en un año normal."],
     ["""
def $f($a):
    if $a == 2:
        return 28
    if $a in (4, 6, 9, 11):
        return 30
    return 31
""", """
def $f($a):
    dias = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return dias[$a - 1]
"""],
     lambda rng, c: [(rng.randint(1, 12),) for _ in range(5)])

task("num_grade", ["calificacion", "nota", "grade"], [["puntos"], ["nota"], ["score"]],
     ["Escribe una función que convierta una nota de 0 a 100 en letra: 'A' desde 90, 'B' desde 80, 'C' desde 70, 'D' desde 60 y 'F' por debajo.",
      "Devuelve la letra de la calificación: A (90-100), B (80-89), C (70-79), D (60-69) o F (menos de 60).",
      "Clasifica una puntuación entre 0 y 100 en las letras A, B, C, D o F."],
     ["""
def $f($a):
    if $a >= 90:
        return "A"
    elif $a >= 80:
        return "B"
    elif $a >= 70:
        return "C"
    elif $a >= 60:
        return "D"
    return "F"
"""],
     lambda rng, c: [(rng.randint(0, 100),) for _ in range(6)])

task("num_triangle_kind", ["tipo_triangulo", "clasificar_triangulo", "triangle_type"], [["a", "b", "c"], ["x", "y", "z"]],
     ["Escribe una función que clasifique un triángulo por sus lados: 'equilatero' si son iguales, 'isosceles' si dos lo son y 'escaleno' si ninguno.",
      "Devuelve 'equilatero', 'isosceles' o 'escaleno' según cuántos lados iguales tenga el triángulo.",
      "Dados los tres lados de un triángulo, di qué tipo es (equilatero, isosceles o escaleno)."],
     ["""
def $f($a, $b, $c):
    if $a == $b == $c:
        return "equilatero"
    if $a == $b or $b == $c or $a == $c:
        return "isosceles"
    return "escaleno"
"""],
     lambda rng, c: [(rng.randint(1, 4), rng.randint(1, 4), rng.randint(1, 4)) for _ in range(6)])

task("num_celsius", ["celsius_a_fahrenheit", "a_fahrenheit", "to_fahrenheit"], [["celsius"], ["c"], ["grados"]],
     ["Escribe una función que convierta una temperatura de grados Celsius a Fahrenheit.",
      "Devuelve los grados Fahrenheit equivalentes: F = C * 9 / 5 + 32.",
      "Convierte de Celsius a Fahrenheit."],
     ["""
def $f($a):
    return $a * 9 / 5 + 32
"""],
     lambda rng, c: [(rng.randint(-40, 100),) for _ in range(5)], float_out=True)

task("num_average", ["promedio", "media", "average"], NUMS,
     ["Escribe una función que calcule el promedio de una lista de números; si está vacía, devuelve 0.",
      "Devuelve la media aritmética de los valores de una lista (0 para la lista vacía).",
      "Calcula la media de una lista de enteros."],
     ["""
def $f($a):
    if not $a:
        return 0
    return sum($a) / len($a)
""", """
def $f($a):
    if len($a) == 0:
        return 0
    total = 0
    for x in $a:
        total += x
    return total / len($a)
"""],
     lambda rng, c: lists_of(rng), float_out=True)

# --- dictionaries ------------------------------------------------------------

task("dict_invert", ["invertir_diccionario", "invertir", "invert_dict"], [["d"], ["dic"], ["mapa"]],
     ["Escribe una función que intercambie claves y valores de un diccionario (los valores son todos distintos).",
      "Devuelve un diccionario nuevo donde cada valor pasa a ser clave y cada clave, valor.",
      "Invierte un diccionario."],
     ["""
def $f($a):
    return {v: k for k, v in $a.items()}
""", """
def $f($a):
    resultado = {}
    for k in $a:
        resultado[$a[k]] = k
    return resultado
"""],
     lambda rng, c: [(dict(zip(rng.sample(WORDS, n), rng.sample(range(100), n))),) for n in [rng.randint(0, 4) for _ in range(4)]])

task("dict_sum_values", ["sumar_valores", "total_valores", "sum_values"], [["d"], ["precios"], ["dic"]],
     ["Escribe una función que sume todos los valores de un diccionario.",
      "Devuelve la suma de los valores numéricos de un diccionario.",
      "Calcula el total de los valores de un diccionario."],
     ["""
def $f($a):
    return sum($a.values())
""", """
def $f($a):
    total = 0
    for k in $a:
        total += $a[k]
    return total
"""],
     lambda rng, c: [(dict(zip(rng.sample(WORDS, n), [rng.randint(0, 50) for _ in range(n)])),) for n in [rng.randint(0, 5) for _ in range(4)]])

task("dict_argmax", ["clave_del_maximo", "mayor_valor", "key_of_max"], [["d"], ["puntos"], ["dic"]],
     ["Escribe una función que devuelva la clave con el mayor valor de un diccionario no vacío.",
      "Encuentra la clave asociada al valor más grande del diccionario (los valores son distintos).",
      "Devuelve qué clave tiene el valor máximo."],
     ["""
def $f($a):
    mejor = None
    for k in $a:
        if mejor is None or $a[k] > $a[mejor]:
            mejor = k
    return mejor
""", """
def $f($a):
    return max($a, key=lambda k: $a[k])
"""],
     lambda rng, c: [(dict(zip(rng.sample(WORDS, n), rng.sample(range(100), n))),) for n in [rng.randint(1, 5) for _ in range(4)]])

task("dict_filter", ["filtrar_diccionario", "mayores_que", "filter_dict"], [["d", "minimo"], ["dic", "limite"], ["notas", "umbral"]],
     ["Escribe una función que devuelva un diccionario solo con las entradas cuyo valor es mayor que un mínimo.",
      "Filtra un diccionario dejando las claves con valor estrictamente mayor que k.",
      "Devuelve las parejas clave-valor del diccionario con valores por encima del umbral."],
     ["""
def $f($a, $b):
    return {k: v for k, v in $a.items() if v > $b}
""", """
def $f($a, $b):
    resultado = {}
    for k in $a:
        if $a[k] > $b:
            resultado[k] = $a[k]
    return resultado
"""],
     lambda rng, c: [(dict(zip(rng.sample(WORDS, n), [rng.randint(0, 10) for _ in range(n)])), rng.randint(2, 7))
                     for n in [rng.randint(0, 5) for _ in range(4)]])

task("dict_from_lists", ["crear_diccionario", "zip_dict", "dict_from_lists"], [["claves", "valores"], ["keys", "values"], ["a", "b"]],
     ["Escribe una función que construya un diccionario a partir de una lista de claves y otra de valores de la misma longitud.",
      "Devuelve un diccionario que asocie cada clave de la primera lista con el valor en la misma posición de la segunda.",
      "Une dos listas en un diccionario clave-valor."],
     ["""
def $f($a, $b):
    return dict(zip($a, $b))
""", """
def $f($a, $b):
    resultado = {}
    for i in range(len($a)):
        resultado[$a[i]] = $b[i]
    return resultado
"""],
     lambda rng, c: [keys_and_values(rng) for _ in range(4)])

task("dict_count", ["contar_elementos", "frecuencias", "count_items"], NUMS,
     ["Escribe una función que devuelva un diccionario con cuántas veces aparece cada elemento de una lista.",
      "Cuenta las apariciones de cada valor de una lista y devuélvelas en un diccionario.",
      "Devuelve la frecuencia de cada número de la lista."],
     ["""
def $f($a):
    cuenta = {}
    for x in $a:
        cuenta[x] = cuenta.get(x, 0) + 1
    return cuenta
"""],
     lambda rng, c: lists_of(rng, lo=0, hi=5))

task("dict_group_by_length", ["agrupar_por_largo", "por_longitud", "group_by_length"], WLIST,
     ["Escribe una función que agrupe una lista de palabras por su longitud en un diccionario de listas.",
      "Devuelve un diccionario cuya clave es un largo y cuyo valor es la lista de palabras con ese largo, en orden.",
      "Clasifica las palabras según su número de letras."],
     ["""
def $f($a):
    grupos = {}
    for p in $a:
        if len(p) not in grupos:
            grupos[len(p)] = []
        grupos[len(p)].append(p)
    return grupos
"""],
     lambda rng, c: [(word_list(rng),) for _ in range(5)])

task("dict_merge_sum", ["combinar_diccionarios", "sumar_diccionarios", "merge_dicts"], [["a", "b"], ["d1", "d2"], ["x", "y"]],
     ["Escribe una función que combine dos diccionarios sumando los valores de las claves que están en ambos.",
      "Devuelve un diccionario con todas las claves de los dos; si una clave está en ambos, su valor es la suma.",
      "Une dos diccionarios de números sumando los valores repetidos."],
     ["""
def $f($a, $b):
    resultado = dict($a)
    for k in $b:
        resultado[k] = resultado.get(k, 0) + $b[k]
    return resultado
"""],
     lambda rng, c: [tuple(dict(zip(rng.sample(WORDS[:8], n), [rng.randint(0, 9) for _ in range(n)]))
                           for n in [rng.randint(0, 4), rng.randint(0, 4)]) for _ in range(4)])

# --- matrices ----------------------------------------------------------------

MAT = [["matriz"], ["m"], ["tabla"], ["grid"]]


def matrix(rng, rows=None, cols=None, lo=0, hi=9):
    rows = rows if rows is not None else rng.randint(1, 4)
    cols = cols if cols is not None else rng.randint(1, 4)
    return [[rng.randint(lo, hi) for _ in range(cols)] for _ in range(rows)]


def square_matrix(rng):
    n = rng.randint(1, 4)
    return matrix(rng, n, n)


task("mat_transpose", ["transponer", "traspuesta", "transpose"], MAT,
     ["Escribe una función que devuelva la traspuesta de una matriz dada como lista de filas.",
      "Intercambia filas por columnas en una matriz rectangular.",
      "Devuelve la matriz transpuesta."],
     ["""
def $f($a):
    return [[fila[j] for fila in $a] for j in range(len($a[0]))]
""", """
def $f($a):
    resultado = []
    for j in range(len($a[0])):
        columna = []
        for fila in $a:
            columna.append(fila[j])
        resultado.append(columna)
    return resultado
"""],
     lambda rng, c: [(matrix(rng),) for _ in range(4)])

task("mat_sum", ["suma_matriz", "total_matriz", "matrix_sum"], MAT,
     ["Escribe una función que sume todos los elementos de una matriz.",
      "Devuelve la suma de todos los números de una lista de listas.",
      "Calcula el total de una matriz de enteros."],
     ["""
def $f($a):
    return sum(sum(fila) for fila in $a)
""", """
def $f($a):
    total = 0
    for fila in $a:
        for x in fila:
            total += x
    return total
"""],
     lambda rng, c: [(matrix(rng),) for _ in range(4)])

task("mat_diagonal", ["suma_diagonal", "traza", "trace"], MAT,
     ["Escribe una función que sume los elementos de la diagonal principal de una matriz cuadrada.",
      "Devuelve la traza de una matriz cuadrada.",
      "Calcula la suma de los elementos m[i][i]."],
     ["""
def $f($a):
    return sum($a[i][i] for i in range(len($a)))
""", """
def $f($a):
    total = 0
    for i in range(len($a)):
        total += $a[i][i]
    return total
"""],
     lambda rng, c: [(square_matrix(rng),) for _ in range(4)])

task("mat_row_sums", ["suma_filas", "sumas_por_fila", "row_sums"], MAT,
     ["Escribe una función que devuelva la suma de cada fila de una matriz.",
      "Devuelve una lista con el total de cada fila.",
      "Calcula la suma de cada fila de una lista de listas."],
     ["""
def $f($a):
    return [sum(fila) for fila in $a]
"""],
     lambda rng, c: [(matrix(rng),) for _ in range(4)])

task("mat_col_sums", ["suma_columnas", "sumas_por_columna", "column_sums"], MAT,
     ["Escribe una función que devuelva la suma de cada columna de una matriz rectangular.",
      "Devuelve una lista con el total de cada columna.",
      "Calcula la suma por columnas de una matriz."],
     ["""
def $f($a):
    return [sum(fila[j] for fila in $a) for j in range(len($a[0]))]
"""],
     lambda rng, c: [(matrix(rng),) for _ in range(4)])

task("mat_identity", ["identidad", "matriz_identidad", "identity"], N,
     ["Escribe una función que devuelva la matriz identidad de tamaño n como lista de listas.",
      "Genera una matriz n x n con unos en la diagonal y ceros en el resto.",
      "Devuelve la identidad de orden n."],
     ["""
def $f($a):
    return [[1 if i == j else 0 for j in range($a)] for i in range($a)]
"""],
     lambda rng, c: [(rng.randint(0, 4),) for _ in range(4)])


# ----------------------------------------------------------------------------
# List aggregates: an aggregate of the elements that pass a test, maybe
# transformed, e.g. "the sum of the squares of the odd numbers"

def predicates(rng):
    k = rng.randint(1, 9)
    m = rng.randint(2, 6)
    lo = rng.randint(-3, 3)
    hi = lo + rng.randint(2, 8)
    d = rng.randint(0, 9)
    return [
        # signature; after "los números" / "un número"; after "que" (plural / singular); test on x
        ("even", "pares", "par", "son pares", "es par", "x % 2 == 0"),
        ("odd", "impares", "impar", "son impares", "es impar", "x % 2 != 0"),
        ("pos", "positivos", "positivo", "son positivos", "es positivo", "x > 0"),
        ("neg", "negativos", "negativo", "son negativos", "es negativo", "x < 0"),
        (f"gt{k}", f"mayores que {k}", f"mayor que {k}", f"son mayores que {k}", f"es mayor que {k}", f"x > {k}"),
        (f"lt{k}", f"menores que {k}", f"menor que {k}", f"son menores que {k}", f"es menor que {k}", f"x < {k}"),
        (f"mul{m}", f"múltiplos de {m}", f"múltiplo de {m}", f"son múltiplos de {m}", f"es múltiplo de {m}", f"x % {m} == 0"),
        (f"in{lo}_{hi}", f"entre {lo} y {hi} (ambos incluidos)", f"entre {lo} y {hi} (ambos incluidos)",
         f"están entre {lo} y {hi}, ambos incluidos", f"está entre {lo} y {hi}, ambos incluidos", f"{lo} <= x <= {hi}"),
        ("nz", "distintos de cero", "distinto de cero", "no son cero", "no es cero", "x != 0"),
        (f"end{d}", f"que terminan en {d}", f"que termina en {d}", f"terminan en {d}", f"termina en {d}", f"abs(x) % 10 == {d}"),
    ]


TRANSFORMS = [
    # signature, "the ... of" phrase, expression
    ("id", "", "x"),
    ("sq", "los cuadrados de ", "x * x"),
    ("dbl", "los dobles de ", "2 * x"),
    ("abs", "los valores absolutos de ", "abs(x)"),
]


def gen_list_aggregate(rng):
    sig_p, pl, sg, vpl, vsg, test = rng.choice(predicates(rng))
    agg = rng.choice(["sum", "count", "filter", "map_filter", "max", "min", "all", "any", "first_index", "product"])
    name_stem = {"even": "pares", "odd": "impares", "pos": "positivos", "neg": "negativos", "nz": "no_cero"}.get(sig_p)
    xs = rng.choice(["numeros", "lista", "nums", "valores", "xs"])
    tsig, tphrase, texpr = ("id", "", "x")
    if agg == "sum":
        tsig, tphrase, texpr = rng.choice(TRANSFORMS)
    elif agg == "map_filter":
        tsig, tphrase, texpr = rng.choice(TRANSFORMS[1:])
    lst = "una lista de enteros"
    if agg == "sum":
        what = f"la suma de {tphrase}los números {pl}"
        prompts = [f"Escribe una función que reciba {lst} y devuelva {what}.",
                   f"Calcula {what} de una lista.",
                   f"Dada {lst}, devuelve {what}; si no hay ninguno, el resultado es 0."]
        stem = "suma"
        codes = [f"def $f({xs}):\n    total = 0\n    for x in {xs}:\n        if {test}:\n            total += {texpr}\n    return total\n",
                 f"def $f({xs}):\n    return sum({texpr} for x in {xs} if {test})\n"]
    elif agg == "count":
        prompts = [f"Escribe una función que cuente cuántos números {pl} hay en {lst}.",
                   f"Devuelve la cantidad de elementos de una lista que {vpl}.",
                   f"Cuenta los números {pl} de una lista."]
        stem = "contar"
        codes = [f"def $f({xs}):\n    cuenta = 0\n    for x in {xs}:\n        if {test}:\n            cuenta += 1\n    return cuenta\n",
                 f"def $f({xs}):\n    return sum(1 for x in {xs} if {test})\n",
                 f"def $f({xs}):\n    return len([x for x in {xs} if {test}])\n"]
    elif agg == "filter":
        prompts = [f"Escribe una función que devuelva una lista con los números {pl} de {lst}, en el mismo orden.",
                   f"Filtra una lista dejando solo los elementos que {vpl}.",
                   f"Devuelve los números {pl} de una lista."]
        stem = "filtrar"
        codes = [f"def $f({xs}):\n    return [x for x in {xs} if {test}]\n",
                 f"def $f({xs}):\n    resultado = []\n    for x in {xs}:\n        if {test}:\n            resultado.append(x)\n    return resultado\n"]
    elif agg == "map_filter":
        prompts = [f"Escribe una función que devuelva una lista con {tphrase}los números {pl} de {lst}.",
                   f"Devuelve {tphrase}los elementos de una lista que {vpl}, en orden.",
                   f"Calcula {tphrase}los números {pl} de una lista y devuélvelos en una lista."]
        stem = "transformar"
        codes = [f"def $f({xs}):\n    return [{texpr} for x in {xs} if {test}]\n",
                 f"def $f({xs}):\n    resultado = []\n    for x in {xs}:\n        if {test}:\n            resultado.append({texpr})\n    return resultado\n"]
    elif agg in ("max", "min"):
        word_es = "mayor" if agg == "max" else "menor"
        size = "más grande" if agg == "max" else "más pequeño"
        op = ">" if agg == "max" else "<"
        prompts = [f"Escribe una función que devuelva el {word_es} de los números {pl} de una lista, o None si no hay ninguno.",
                   f"Encuentra el {word_es} elemento de una lista que {vsg}. Si no existe, devuelve None.",
                   f"Devuelve el número {size} de la lista que {vsg}, o None si no hay ninguno."]
        stem = word_es
        codes = [f"def $f({xs}):\n    mejor = None\n    for x in {xs}:\n        if {test} and (mejor is None or x {op} mejor):\n            mejor = x\n    return mejor\n",
                 f"def $f({xs}):\n    candidatos = [x for x in {xs} if {test}]\n    if not candidatos:\n        return None\n    return {agg}(candidatos)\n"]
    elif agg == "all":
        prompts = [f"Escribe una función que diga si todos los números de una lista {vpl} (True para la lista vacía).",
                   f"Devuelve True si cada elemento de la lista {vsg}.",
                   f"Comprueba si todos los valores de una lista {vpl}."]
        stem = "todos"
        codes = [f"def $f({xs}):\n    for x in {xs}:\n        if not ({test}):\n            return False\n    return True\n",
                 f"def $f({xs}):\n    return all({test} for x in {xs})\n"]
    elif agg == "any":
        prompts = [f"Escribe una función que diga si una lista contiene al menos un número {sg}.",
                   f"Devuelve True si algún elemento de la lista {vsg}.",
                   f"Comprueba si hay algún número {sg} en una lista."]
        stem = "hay"
        codes = [f"def $f({xs}):\n    for x in {xs}:\n        if {test}:\n            return True\n    return False\n",
                 f"def $f({xs}):\n    return any({test} for x in {xs})\n"]
    elif agg == "first_index":
        prompts = [f"Escribe una función que devuelva la posición del primer número {sg} de una lista, o -1 si no hay.",
                   f"Encuentra el índice del primer elemento que {vsg}. Si ninguno lo cumple, devuelve -1.",
                   f"Devuelve dónde está el primer número {sg} de la lista (o -1)."]
        stem = "posicion"
        codes = [f"def $f({xs}):\n    for i in range(len({xs})):\n        x = {xs}[i]\n        if {test}:\n            return i\n    return -1\n",
                 f"def $f({xs}):\n    for i, x in enumerate({xs}):\n        if {test}:\n            return i\n    return -1\n"]
    else:  # product
        prompts = [f"Escribe una función que devuelva el producto de los números {pl} de una lista (1 si no hay ninguno).",
                   f"Multiplica entre sí los elementos de una lista que {vpl} y devuelve el resultado (1 si no hay ninguno).",
                   f"Calcula el producto de los números {pl} de una lista."]
        stem = "producto"
        codes = [f"def $f({xs}):\n    producto = 1\n    for x in {xs}:\n        if {test}:\n            producto *= x\n    return producto\n"]
    if name_stem and rng.random() < 0.7:
        names = [f"{stem}_{name_stem}", f"{stem}_de_{name_stem}"]
    else:
        names = [stem, f"{stem}_si", f"{stem}_filtrado"]
    name = rng.choice(names)
    pi = rng.randrange(len(prompts))
    return {
        "task": "list_aggregate", "signature": f"agg/{agg}/{sig_p}/{tsig}/p{pi}",
        "name": name, "prompt": prompts[pi], "code": rng.choice(codes).replace("$f", name),
        "inputs": [(int_list(rng, -10, 20, 0, 8),) for _ in range(5)] + [([],)], "float_out": False,
    }


# ----------------------------------------------------------------------------

def gen_simple(rng, t):
    params = rng.choice(t.params)
    names = {"f": rng.choice(t.names), **dict(zip("abc", params))}
    consts = t.consts(rng)
    pi = rng.randrange(len(t.prompts))
    code = string.Template(rng.choice(t.codes).strip() + "\n").substitute(names, **consts)
    prompt = string.Template(t.prompts[pi]).substitute(names, **consts)
    return {
        "task": t.sig, "signature": f"{t.sig}/{'_'.join(str(consts[k]) for k in sorted(consts))}/p{pi}",
        "name": names["f"], "prompt": prompt, "code": code, "inputs": t.inputs(rng, consts), "float_out": t.float_out,
    }


def make_tests(code, name, inputs, float_out):
    env = {}
    exec(code, env)  # noqa: S102 - our own solutions
    fn = env[name]
    tests, seen = [], set()
    for args in inputs:
        call = f"{name}({', '.join(repr(a) for a in args)})"
        if call in seen:
            continue
        seen.add(call)
        out = fn(*copy.deepcopy(args))  # inputs are valid by construction: an exception is a bug here
        if float_out:
            tests.append(f"assert abs({call} - {round(out, 6)!r}) < 1e-6")
        else:
            tests.append(f"assert {call} == {out!r}")
    return tests


def split_of(signature):
    h = int(hashlib.sha1(signature.encode()).hexdigest(), 16) % 1000
    return "test" if h < 10 else "validation" if h < 20 else "train"


def generate(rng, n):
    weights = [t.weight for t in TASKS] + [len(TASKS) * 0.5]  # list aggregates: a third of the problems
    makers = [lambda r, t=t: gen_simple(r, t) for t in TASKS] + [gen_list_aggregate]
    seen = set()
    made = misses = 0
    while made < n:
        p = rng.choices(makers, weights)[0](rng)
        key = (p["prompt"], p["code"])
        if key in seen:
            misses += 1
            if misses > 20000:  # in a row: the templates have run out of new problems
                print(f"stopping at {made}: no new problems in {misses} tries", file=sys.stderr)
                return
            continue
        tests = make_tests(p["code"], p["name"], p["inputs"], p["float_out"])
        if len(tests) < 2:
            continue
        seen.add(key)
        made += 1
        misses = 0
        yield {
            "id": f"gen/{made}", "source": "gen", "license": "MIT", "split": split_of(p["signature"]),
            "task": p["task"], "signature": p["signature"], "prompt_es": p["prompt"],
            "code": p["code"], "tests": tests, "setup": "",
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, required=True, help="number of distinct problems")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    count = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for row in generate(rng, args.n):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    print(f"wrote {count} problems ({len(TASKS)} task types plus list aggregates) to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()

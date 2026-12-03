#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 4. MergeSort, Counting, Radix и HeapSort: оценка производительности — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-04 и правилами использования генеративного ИИ
(docs/ai-verification.md). QuickSort перенесите из собственной ЛР 3.

Запуск: python lab04-mergesort-linear-heapsort-starter.py --variant N
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
import traceback

# ---------------------------------------------------------------------------
# 1. Сортировки (реализуются вручную; sorted() используется только как эталон)
# ---------------------------------------------------------------------------


def merge(left: list, right: list, key) -> list:
    """Стабильное слияние двух отсортированных списков в новый список.
    Стабильность: при равенстве ключей элемент из left идёт раньше.
    Сложность: Θ(n), где n = len(left) + len(right).
    """
    result = []
    i, j = 0, 0
    # Пока есть элементы в обеих половинах
    while i < len(left) and j < len(right):
        # <= (не <!) обеспечивает стабильность: при равенстве берём из left
        if key(left[i]) <= key(right[j]):
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    # Докладываем остаток (одна из половин уже пуста)
    result.extend(left[i:])
    result.extend(right[j:])
    return result


def merge_sort(a: list, key=lambda x: x) -> list:
    """MergeSort: возвращает новый отсортированный список.
    Сложность: Θ(n log n) в лучшем, среднем и худшем случаях.
    Память: Θ(n) — создаётся новый список при каждом слиянии.
    Стабильность: Да (благодаря стабильному merge).
    """
    if len(a) <= 1:  # базовый случай: 0 или 1 элемент уже отсортированы
        return list(a)
    mid = len(a) // 2
    left = merge_sort(a[:mid], key)      # сортируем левую половину
    right = merge_sort(a[mid:], key)     # сортируем правую половину
    return merge(left, right, key)       # сливаем


def counting_sort(a: list[int], key_max: int) -> list[int]:
    """Устойчивая сортировка подсчётом: ключи — целые из диапазона [0, key_max].
    Сложность: Θ(n + k), где k = key_max + 1.
    Память: Θ(n + k) — массив счётчиков + результат.
    Стабильность: Да (благодаря проходу с конца).
    Ограничение: работает только для целых ключей из небольшого диапазона.
    """
    n = len(a)
    k = key_max + 1  # размер массива счётчиков
    count = [0] * k
    # Шаг 1: считаем частоты
    for x in a:
        count[x] += 1
    # Шаг 2: префиксные суммы (count[v] = позиция следующего элемента со значением v)
    for v in range(1, k):
        count[v] += count[v - 1]
    # Шаг 3: расставляем элементы с конца (для устойчивости)
    result = [0] * n
    for i in range(n - 1, -1, -1):
        x = a[i]
        count[x] -= 1  # позиция уменьшается, т.к. мы ставим с конца
        result[count[x]] = x
    return result


def radix_sort_lsd(a: list[int]) -> list[int]:
    """RadixSort LSD по десятичным разрядам, неотрицательные целые.
    Сложность: Θ(d · (n + k)), где d — число разрядов, k = 10 (цифры 0-9).
    Поскольку k константа, сложность Θ(d · n).
    Память: Θ(n + k) — вспомогательный массив + счётчики.
    Стабильность: Да (благодаря устойчивой counting_sort внутри).
    Ограничение: только неотрицательные целые (или нужно обрабатывать знак отдельно).
    """
    if not a:
        return []
    max_val = max(a)
    exp = 1  # текущий разряд: 1, 10, 100, ...
    result = list(a)
    while max_val // exp > 0:
        # Устойчивая сортировка по текущему разряду через counting sort
        # Цифра текущего разряда: (x // exp) % 10, диапазон 0..9
        k = 9  # максимальная цифра
        count = [0] * (k + 1)
        for x in result:
            digit = (x // exp) % 10
            count[digit] += 1
        for v in range(1, k + 1):
            count[v] += count[v - 1]
        new_result = [0] * len(result)
        for i in range(len(result) - 1, -1, -1):
            x = result[i]
            digit = (x // exp) % 10
            count[digit] -= 1
            new_result[count[digit]] = x
        result = new_result
        exp *= 10
    return result


def sift_down(a: list[int], i: int, n: int) -> None:
    """Просейка вниз элемента i в куче a[0:n] (max-heap), на месте.
    Сложность: O(log n) — высота кучи.
    """
    while True:
        largest = i
        left = 2 * i + 1
        right = 2 * i + 2
        # Находим наибольший из трёх: родитель и два ребёнка
        if left < n and a[left] > a[largest]:
            largest = left
        if right < n and a[right] > a[largest]:
            largest = right
        # Если родитель уже наибольший — куча восстановлена
        if largest == i:
            break
        # Иначе меняем с наибольшим ребёнком и продолжаем спуск
        a[i], a[largest] = a[largest], a[i]
        i = largest


def heap_sort(a: list[int]) -> None:
    """HeapSort in-place: сортирует список a на месте, без вспомогательного массива.
    Сложность: Θ(n log n) в лучшем, среднем и худшем случаях.
    Память: O(1) — сортировка на месте.
    Стабильность: Нет (при просейке равные элементы могут менять порядок).
    """
    n = len(a)
    # Фаза 1: построение max-кучи
    # Идём от последнего внутреннего узла к корню
    for i in range(n // 2 - 1, -1, -1):
        sift_down(a, i, n)
    # Фаза 2: извлечение максимумов
    for end in range(n - 1, 0, -1):
        # Меняем корень (максимум) с последним элементом кучи
        a[0], a[end] = a[end], a[0]
        # Просеиваем новый корень вниз в куче размера end
        sift_down(a, 0, end)


def quick_sort(a: list[int]) -> list[int]:
    """QuickSort с рандомизацией опорного элемента.
    Сложность: Θ(n log n) в среднем, Θ(n²) в худшем (но рандомизация делает худший случай практически невозможным).
    Память: O(log n) — глубина рекурсии.
    Стабильность: Нет.
    """
    if len(a) <= 1:
        return list(a)
    import random
    pivot = a[random.randint(0, len(a) - 1)]
    left = [x for x in a if x < pivot]
    middle = [x for x in a if x == pivot]
    right = [x for x in a if x > pivot]
    return quick_sort(left) + middle + quick_sort(right)


# ---------------------------------------------------------------------------
# 2. Верификация: инварианты + сверка с эталоном sorted()
#    (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def heap_sorted(a: list[int]) -> list[int]:
    """heap_sort сортирует на месте: проверяется тот список, который ему передали."""
    buf = list(a)
    heap_sort(buf)
    return buf


# Каждая функция возвращает отсортированный список; ключи — целые из [0, 999].
SORTS = {
    "merge_sort": lambda a: merge_sort(a),
    "counting_sort": lambda a: counting_sort(a, key_max=999),
    "radix_sort_lsd": lambda a: radix_sort_lsd(a),
    "heap_sort": lambda a: heap_sorted(a),
    "quick_sort": lambda a: quick_sort(a),
}


def check_sort(fn) -> None:
    """Граничные случаи, инварианты сортировки и сверка с эталоном sorted()."""
    boundary = [
        [],                    # пустой массив
        [7],                   # один элемент
        [0],                   # нулевой ключ
        [5, 5, 5],             # все элементы равны
        [1, 2, 3, 4, 5],       # уже отсортирован
        [5, 4, 3, 2, 1],       # обратный порядок
    ]
    for a in boundary:
        res = fn(list(a))
        expect(isinstance(res, list), f"на {a} возвращён {type(res).__name__}, а не список")
        expect(res == sorted(a), f"на {a} получено {res}, ожидалось {sorted(a)}")

    # Случайные тесты: инвариант перестановки + сверка с эталоном
    rng = random.Random(0)
    for _ in range(200):
        a = [rng.randint(0, 999) for _ in range(rng.randint(0, 60))]
        res = fn(list(a))
        expect(sorted(res) == sorted(a), f"не перестановка входа {a}: получено {res}")
        expect(res == sorted(a), f"расходится с sorted() на {a}: получено {res}")


def check_merge_stability() -> None:
    """Стабильность слияния на парах (ключ, порядковый номер): эталон sorted() стабилен,
    поэтому при равных ключах порядок номеров обязан совпасть."""
    rng = random.Random(0)
    pairs = [(rng.randint(0, 5), i) for i in range(100)]
    got = merge_sort(pairs, key=lambda p: p[0])
    expect(got == sorted(pairs, key=lambda p: p[0]),
           "merge_sort нестабилен: при равных ключах нарушен исходный порядок номеров")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    # fn=fn фиксирует функцию текущего шага цикла (иначе все лямбды увидят последнюю)
    checks = [(name, lambda fn=fn: check_sort(fn)) for name, fn in SORTS.items()]
    checks.append(("стабильность merge_sort", check_merge_stability))
    failed = 0
    print("self_check:")
    for name, check in checks:
        try:
            check()
        except NotImplementedError as err:
            where = traceback.extract_tb(err.__traceback__)[-1].name
            print(f"  {name}: не реализовано — {where} (TODO)")
            failed += 1
        except SelfCheckError as err:
            print(f"  {name}: ОШИБКА — {err}")
            failed += 1
        except Exception:  # noqa: BLE001 — падение реализации тоже результат проверки
            print(f"  {name}: ИСКЛЮЧЕНИЕ")
            traceback.print_exc(file=sys.stdout)
            failed += 1
        else:
            print(f"  {name}: OK")
    # Собственные проверки:
    # 1. Свойство кучи после построения
    def is_heap(a: list[int], n: int) -> bool:
        for i in range(n // 2):
            left = 2 * i + 1
            right = 2 * i + 2
            if left < n and a[i] < a[left]:
                return False
            if right < n and a[i] < a[right]:
                return False
        return True

    rng_heap = random.Random(42)
    for _ in range(50):
        n = rng_heap.randint(1, 100)
        a = [rng_heap.randint(0, 999) for _ in range(n)]
        buf = list(a)
        # Построение кучи (как в heap_sort, фаза 1)
        for i in range(n // 2 - 1, -1, -1):
            sift_down(buf, i, n)
        expect(is_heap(buf, n), f"свойство кучи нарушено после построения на {a}")

    # 2. Устойчивость поразрядного прохода radix
    a_with_dupes = [5, 3, 5, 1, 3, 5]
    res = radix_sort_lsd(a_with_dupes)
    expect(res == [1, 3, 3, 5, 5, 5], f"radix_sort_lsd неверен на {a_with_dupes}: {res}")
    if failed:
        raise SystemExit(f"self_check: не пройдено разделов — {failed}; "
                         f"замеры выполняются только после всех проверок.")
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 3. Бенчмарк (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5
SMALL_KEY_MAX = 100        # узкий диапазон: counting уместен
WIDE_KEY_MAX = 10**9       # широкий диапазон: counting теряет смысл (обсудить в отчёте)


def make_datasets(rng: random.Random, n: int) -> dict[str, list[int]]:
    """Массивы разных распределений и диапазонов ключей для размера n."""
    almost = list(range(n))
    for _ in range(max(1, n // 100)):  # ~1 % случайных обменов
        i, j = rng.randrange(n), rng.randrange(n)
        almost[i], almost[j] = almost[j], almost[i]
    return {
        "random_wide": [rng.randint(0, WIDE_KEY_MAX) for _ in range(n)],
        "random_small": [rng.randint(0, SMALL_KEY_MAX) for _ in range(n)],
        "sorted": list(range(n)),
        "reversed": list(range(n, 0, -1)),
        "almost_sorted": almost,
    }


def bench(fn, data: list[int]) -> float:
    """Медиана времени fn на копии data по REPEATS запускам, с прогревом.

    Каждый запуск получает свежую копию: сортировка на месте не должна
    превращать последующие запуски в сортировку уже отсортированного массива.
    """
    fn(list(data))  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        buf = list(data)
        t0 = time.perf_counter()
        fn(buf)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> None:
    rng = random.Random(seed)
    algorithms = [
        ("merge_sort", merge_sort),
        ("counting_sort", lambda a: counting_sort(a, key_max=max(a, default=0))),
        ("radix_sort_lsd", radix_sort_lsd),
        ("heap_sort", heap_sort),
        ("quick_sort (ЛР 3)", quick_sort),
        ("sorted() (эталон)", sorted),
    ]
    for n in SIZES:
        datasets = make_datasets(rng, n)
        print(f"\nn = {n}:")
        for dist_name, data in datasets.items():
            print(f"  распределение {dist_name}:")
            for algo_name, fn in algorithms:
                if algo_name == "counting_sort" and dist_name == "random_wide":
                    # счётчики размера ~10^9 не помещаются в память — граница
                    # применимости counting; зафиксировать в таблице свойств
                    print(f"    {algo_name:>18}: пропуск (диапазон ключей)")
                    continue
                print(f"    {algo_name:>18}: t = {bench(fn, data):.6f} c")
    # TODO: построить log-log графики (matplotlib) по каждому распределению;
    # TODO: заполнить таблицу свойств: время (лучший/средний/худший),
    #       память, стабильность, ограничения — для всех шести сортировок;
    # TODO: объяснить расхождения замеров с асимптотикой в отчёте.


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    run_benchmarks(seed)


if __name__ == "__main__":
    main()

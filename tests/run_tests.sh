#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Hamidreza Keshavarz
# SPDX-License-Identifier: MIT
#
# Build the library and the tests with strict warnings and run them, once
# optimised and once with the address and undefined behaviour sanitizers.
# CC picks the compiler (default cc).
set -e
cd "$(dirname "$0")/.."
CC="${CC:-cc}"
WARN="-std=c99 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wdouble-promotion -Werror"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT

$CC $WARN -O2 -Iinclude src/sefr.c tests/test_sefr.c -lm -o "$out/test_sefr"
"$out/test_sefr"

$CC $WARN -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
    -Iinclude src/sefr.c tests/test_sefr.c -lm -o "$out/test_sefr_san"
"$out/test_sefr_san" > /dev/null
echo "sanitizer run passed"

# Some boards (RT-Thread's QEMU board among them) build with -ffast-math.
$CC $WARN -O3 -ffast-math -Iinclude -c src/sefr.c -o "$out/sefr_fast.o"
$CC $WARN -O2 -Iinclude tests/test_sefr.c "$out/sefr_fast.o" -lm -o "$out/test_sefr_fast"
"$out/test_sefr_fast" > "$out/fast.txt" || { cat "$out/fast.txt"; exit 1; }
echo "-ffast-math run passed"

$CC $WARN -O2 -Iinclude src/sefr.c examples/basic.c -lm -o "$out/basic"
"$out/basic"

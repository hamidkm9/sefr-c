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

$CC $WARN -O2 -Iinclude src/sefr.c examples/basic.c -lm -o "$out/basic"
"$out/basic"

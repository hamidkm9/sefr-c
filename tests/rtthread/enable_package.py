# SPDX-FileCopyrightText: Copyright (c) 2026 Hamidreza Keshavarz
# SPDX-License-Identifier: MIT
"""Turn the SEFR package and its msh example on in a board's rtconfig.h, as
menuconfig would:

    python3 tests/rtthread/enable_package.py path/to/bsp/rtconfig.h
"""

import pathlib
import sys

OPTIONS = """
/* SEFR package, added by sefr-c's tests */
#define PKG_USING_SEFR
#define SEFR_USING_EXAMPLE
#define SEFR_EXAMPLE_FEATURES 3
#define SEFR_EXAMPLE_CLASSES 3
#define PKG_USING_SEFR_LATEST_VERSION
#define PKG_SEFR_VER "latest"

"""


def main():
    path = pathlib.Path(sys.argv[1])
    text = path.read_text(encoding="utf-8")
    end = text.rstrip().rfind("#endif")
    if end < 0 or "PKG_USING_SEFR" in text:
        sys.exit(f"{path}: no closing #endif, or SEFR is already there")
    path.write_text(text[:end] + OPTIONS + text[end:], encoding="utf-8")


if __name__ == "__main__":
    main()

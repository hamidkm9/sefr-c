# SPDX-FileCopyrightText: Copyright (c) 2026 Hamidreza Keshavarz
# SPDX-License-Identifier: MIT
#
# RT-Thread build script for the SEFR package.

from building import *

cwd = GetCurrentDir()
src = Glob('src/*.c')
CPPPATH = [cwd + '/include']

if GetDepend(['SEFR_USING_EXAMPLE']):
    src += [cwd + '/examples/rtthread/sefr_example.c']

group = DefineGroup('sefr', src, depend=['PKG_USING_SEFR'], CPPPATH=CPPPATH)

Return('group')

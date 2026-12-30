# SPDX-FileCopyrightText: Copyright (c) 2026 Hamidreza Keshavarz
# SPDX-License-Identifier: MIT
"""Save an iris model with the CircuitPython SEFR library, to check that the C
library reads the same bytes. Pass the folder that holds sefr.py:

    python tests/data/make_circuitpython_fixture.py ../CircuitPython_SEFR

circuitpython_iris.txt holds the saved model as hex on the first line and the
class the Python model predicts for each iris row on the second.
"""

import pathlib
import sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, sys.argv[1])

from sefr import SEFR  # noqa: E402


def main():
    rows = []
    for line in (HERE / "iris.csv").read_text(encoding="utf-8").split():
        values = line.split(",")
        rows.append(([float(v) for v in values[1:]], int(values[0])))
    model = SEFR(4, 3)
    for x, y in rows:
        model.learn(x, y)
    model.train()
    model.begin_refine()
    for x, y in rows:
        model.refine(x, y)
    model.end_refine()
    restored = SEFR.from_bytes(model.to_bytes())
    predictions = " ".join(str(restored.predict(x)) for x, _ in rows)
    text = model.to_bytes().hex() + "\n" + predictions + "\n"
    (HERE / "circuitpython_iris.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

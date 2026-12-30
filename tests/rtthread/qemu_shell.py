# SPDX-FileCopyrightText: Copyright (c) 2026 Hamidreza Keshavarz
# SPDX-License-Identifier: MIT
"""Boot RT-Thread on QEMU's vexpress-a9 board, type sefr commands into msh, and
check the answers:

    python3 tests/rtthread/qemu_shell.py path/to/rtthread.bin path/to/sd.bin
"""

import os
import re
import select
import subprocess
import sys
import time

PROMPT = b"msh />"

# Each command, text its answer must contain, and for predict the scores the
# same commands give on a computer (tests/run_tests.sh builds the example there).
SESSION = [
    (
        "sefr demo",
        [
            "16.500 C, 47.000 % is cool",
            "21.000 C, 48.000 % is comfortable",
            "27.000 C, 72.000 % is stuffy",
            "The model takes 220 bytes of RAM and saves in 100 bytes",
        ],
        None,
    ),
    ("sefr predict 1 2 3", ["train the model first"], None),
    ("sefr learn 0 1.5 2 3", ["class 0 has 1 readings"], None),
    ("sefr train", ["teach at least two classes first"], None),
    ("sefr learn 0 1 2.25 3", ["class 0 has 2 readings"], None),
    ("sefr learn 1 10 20 30", ["class 1 has 1 readings"], None),
    ("sefr learn 1 11.5 19 31", ["class 1 has 2 readings"], None),
    ("sefr learn 2 -5 -6 -7.5", ["class 2 has 1 readings"], None),
    ("sefr learn 2 -4 -5 -6", ["class 2 has 2 readings"], None),
    ("sefr learn 3 1 2 3", ["the class is a number from 0 to 2"], None),
    ("sefr learn 0 1 x 3", ["not a number: x"], None),
    ("sefr train", ["trained on 6 readings"], None),
    ("sefr predict 1.2 2 3", ["class 0 (scores"], [0.044, -0.820, -0.243]),
    ("sefr predict 10.5 20 30", ["class 1 (scores"], [-0.398, 0.557, -2.069]),
    ("sefr predict -4.5 -5 -7", ["class 2 (scores"], [0.228, -1.428, 0.570]),
    ("sefr info", ["class 2: 2 readings", "trained; 264 bytes of RAM, saves in 132 bytes"], None),
    # "SEFR", format 1, trained, 3 features, 3 classes
    ("sefr save", ["534546520101030003000200000002000000020000000000"], None),
    ("sefr reset", ["forgot everything"], None),
    ("sefr info", ["class 0: 0 readings", "not trained"], None),
]


class Board:
    def __init__(self, kernel, sd):
        command = [
            "qemu-system-arm", "-M", "vexpress-a9", "-smp", "cpus=2", "-kernel", kernel,
            "-sd", sd, "-nographic",
        ]  # fmt: skip
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        self.output = b""

    def read(self, seconds):
        ready, _, _ = select.select([self.process.stdout], [], [], seconds)
        if ready:
            chunk = os.read(self.process.stdout.fileno(), 4096)
            if not chunk:
                raise RuntimeError("QEMU exited")
            self.output += chunk

    def wait_for(self, text, start, seconds):
        """Wait until text appears after start; return where it begins."""
        end = time.monotonic() + seconds
        while (found := self.output.find(text, start)) < 0:
            if time.monotonic() > end:
                raise TimeoutError(f"no {text!r} within {seconds} s")
            self.read(0.2)
        return found

    def settle(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.read(0.2)

    def type(self, line):
        """Type a line one key at a time, as a person at a terminal would."""
        for key in line.encode() + b"\r":
            self.process.stdin.write(bytes([key]))
            self.process.stdin.flush()
            time.sleep(0.01)

    def run(self, command, seconds=30):
        start = len(self.output)
        self.type(command)
        echoed = self.wait_for(command.encode(), start, seconds) + len(command)
        prompt = self.wait_for(PROMPT, echoed, seconds)
        return self.output[echoed:prompt].decode(errors="replace").strip()

    def stop(self):
        self.process.kill()
        self.process.wait()


def scores_of(answer):
    match = re.search(r"\(scores ([-0-9. ]+)\)", answer)
    return [float(v) for v in match.group(1).split()] if match else []


def main():
    board = Board(sys.argv[1], sys.argv[2])
    failures = []
    try:
        board.wait_for(PROMPT, 0, 120)
        board.settle(3)  # let the rest of the boot messages through
        for command, expected, scores in SESSION:
            answer = board.run(command)
            print(f"msh /> {command}\n{answer}\n")
            failures += [
                f"{command!r}: missing {text!r}" for text in expected if text not in answer
            ]
            if scores is not None:
                got = scores_of(answer)
                if len(got) != len(scores) or any(abs(a - b) > 0.002 for a, b in zip(got, scores)):
                    failures.append(f"{command!r}: scores {got}, expected about {scores}")
    except (TimeoutError, RuntimeError) as error:
        failures.append(str(error))
        print(board.output.decode(errors="replace")[-3000:])
    finally:
        board.stop()
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print(f"All {len(SESSION)} sefr commands answered as expected on RT-Thread.")


if __name__ == "__main__":
    main()

# SEFR for C

A classifier that learns on the device, in one pass over sensor readings, written in plain C99 with no dynamic memory. It works with any C compiler and comes as an [RT-Thread](https://www.rt-thread.io) package.

It uses [SEFR](https://arxiv.org/abs/2006.04620), a linear classifier whose training keeps only per-class sums and the range of each feature. Readings can come straight from a sensor and be thrown away. Prediction is one dot product per class, multiclass problems use one-vs-rest, and an optional second pass (linear discriminant analysis on the class scores) often helps with three or more classes.

The same algorithm is in the [Arduino library](https://github.com/hamidkm9/SEFR-Arduino), the [ESPHome component](https://github.com/hamidkm9/esphome-sefr) and the [CircuitPython library](https://github.com/hamidkm9/CircuitPython_SEFR). Models saved by this library and by the CircuitPython library use the same bytes, so one can load what the other saved.

## Use

Add `src/sefr.c` to the build and `include/` to the include path.

```c
#include "sefr.h"

static sefr_word_t storage[SEFR_WORDS(2, 3)]; /* 2 features, 3 classes */
static sefr_t model;

sefr_init(&model, 2, 3, storage, SEFR_WORDS(2, 3));

float reading[2] = {21.5f, 45.0f};
sefr_learn(&model, reading, 1);   /* repeat for every reading you teach */
sefr_train(&model);

int label = sefr_predict(&model, reading);
```

`examples/basic.c` is a complete program that runs on a computer:

```
cc -Iinclude src/sefr.c examples/basic.c -lm -o basic && ./basic
```

## API

| Function | What it does |
|---|---|
| `sefr_init(&m, n_features, n_classes, storage, words)` | Sets up a model in storage of `SEFR_WORDS(n, k)` words. |
| `sefr_learn(&m, x, label)` | Adds one reading. Rejects a label out of range or a NaN or infinite value, and then learns nothing. |
| `sefr_train(&m)` | Computes the model. Needs two classes with readings. Can be called again after learning more. |
| `sefr_predict(&m, x)` | The predicted class, or `SEFR_ERR_STATE` before training. |
| `sefr_scores(&m, x, scores)` | Writes one score per class and returns the best class. |
| `sefr_begin_refine`, `sefr_refine`, `sefr_end_refine` | The optional second pass: call `sefr_refine` for every training reading between the other two. |
| `sefr_set_model(&m, weights, biases)` | Uses weights (`n_classes` rows of `n_features`) and biases trained elsewhere. |
| `sefr_save(&m, out, size)` | Writes everything the model knows in `SEFR_SAVED_SIZE(n, k)` bytes, ready for flash. |
| `sefr_load(&m, data, size)` | Restores a saved model, which then keeps learning where it left off. Rejects damaged data or another size. |
| `sefr_saved_shape(data, size, &n, &k)` | Reads the number of features and classes of saved data, to set up storage before loading it. |
| `sefr_merge(&m, &other)` | Adds what another model learned, as if `m` had learned the same readings: models from several devices, threads or days combine exactly. Train afterwards. |
| `sefr_merge_refine(&m, &other)` | Combines two second passes run over different readings from copies of the same model. |
| `sefr_weight`, `sefr_bias`, `sefr_count`, `sefr_samples`, `sefr_is_trained` | Read the model. |
| `sefr_reset(&m)` | Forgets everything. |

Errors are negative numbers (`SEFR_ERR_ARG`, `SEFR_ERR_STATE`, `SEFR_ERR_DATA`, `SEFR_ERR_NUMERIC`), and `SEFR_OK` is 0. A model is not safe to share between threads without a lock.

## Memory and code size

A model takes `4 × (3·k·n + 2·n + 2·k² + 5·k)` bytes of RAM for `n` features and `k` classes: 308 bytes for 4 features and 3 classes, and about 9 KB for 64 features and 10 classes. A saved model is smaller, `12 + 4·k + 4·(2·n + 2·k·n + k)` bytes, because it leaves out the scratch space of the second pass.

`sefr.c` compiles to about 4 to 5 KB of code with `-Os`: 4.2 KB on an ESP32-S3, 4.6 KB on RISC-V with a hardware FPU, 5.0 KB on a Cortex-M4F. The arithmetic is single precision throughout, so chips with a single-precision FPU never fall back to software doubles.

The sums use compensated (Kahan) addition, which costs one more float per class and feature. Plain float sums drift in long sessions: after two million readings of 0.1, a plain sum gives a mean of 0.0985 and the compensated one 0.1000000. The second pass adds up its k × k scatter the same way, which costs k more floats; with plain sums, a second pass over a few million rows can fail on data where it should not. Some boards build with `-ffast-math`, which normally optimises the compensation away and lets the compiler drop NaN checks, so `sefr.c` is written to keep both under it, and the tests run once with the library built that way.

## RT-Thread

In menuconfig, select `RT-Thread online packages → AI packages → SEFR`. The package can also add an msh command, `sefr`, for trying it from the shell:

```
msh />sefr demo
16.500 C, 47.000 % is cool
21.000 C, 48.000 % is comfortable
27.000 C, 72.000 % is stuffy
The model takes 220 bytes of RAM and saves in 100 bytes
msh />sefr learn 0 1.5 2 3
class 0 has 1 readings
msh />sefr learn 1 10 20 30
class 1 has 1 readings
...
msh />sefr train
trained on 6 readings
msh />sefr predict 1.2 2 3
class 0 (scores 0.044 -0.820 -0.243)
```

The number of features and classes of the shell model are set in menuconfig. msh splits a command into at most `FINSH_ARG_MAX` words (10 by default), and `sefr learn` needs three plus one per feature, so the shell model takes up to 7 features unless `FINSH_ARG_MAX` is raised. `sefr save` prints the model as hex.

The CI builds RT-Thread's QEMU board (`qemu-vexpress-a9`, RT-Thread 5.3.0 and 5.2.2) with the package and the shell example, warnings as errors, then boots it in QEMU and checks the answers to the session above (`tests/rtthread/`).

## Tests

`tests/run_tests.sh` builds the library and the tests with strict warnings, runs them once optimised and once with the address and undefined behaviour sanitizers, and runs the example. Set `CC` to pick the compiler.

The tests compare the weights with an independent NumPy implementation of SEFR, the one the Arduino library is tested against, on the Iris, Wine and Breast Cancer datasets, plain and refined. The largest difference is 7e-5 of the largest weight, and the predictions are the same on every row. They also load a model saved by the CircuitPython library and check that it predicts the same and saves to the same bytes. `tests/data/make_reference.py` regenerates the reference with NumPy.

On those datasets the second pass raises training accuracy on Iris from 135 to 147 of 150 rows and on Breast Cancer from 520 to 527 of 569, and leaves Wine at 173 of 178.

## 中文简介

SEFR 是一种线性分类器，可以直接在设备上从传感器数据中学习，只需对数据扫描一遍。本库为纯 C99 实现，不使用动态内存，模型存储由调用者提供。多分类采用一对多（one-vs-rest），可选的第二遍 LDA 优化在三类及以上时通常能提高准确率。保存的模型格式与 CircuitPython 版本相同。

在 RT-Thread 中使用：在 menuconfig 中选择 `RT-Thread online packages → AI packages → SEFR`，可选开启 msh 示例命令 `sefr`。

## Reference

Hamidreza Keshavarz, Mohammad Saniee Abadeh, Reza Rawassizadeh. *SEFR: A Fast Linear-Time Classifier for Ultra-Low Power Devices.* [arXiv:2006.04620](https://arxiv.org/abs/2006.04620), 2020.

## License

MIT. The test datasets in `tests/data` are from the UCI Machine Learning Repository under CC BY 4.0; see the `.license` files next to them.

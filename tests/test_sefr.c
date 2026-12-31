/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Hamidreza Keshavarz
 * SPDX-License-Identifier: MIT
 *
 * Tests for the SEFR C library. Run from the repository root:
 *     tests/run_tests.sh
 */

#include "sefr.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static int checks = 0;

#define CHECK(cond)                                                         \
    do {                                                                    \
        checks++;                                                           \
        if (!(cond)) {                                                      \
            failures++;                                                     \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                   \
    } while (0)

typedef struct {
    size_t rows;
    size_t features;
    float *x;
    uint16_t *y;
} dataset_t;

static dataset_t load_csv(const char *name, size_t features)
{
    dataset_t d = {0, features, NULL, NULL};
    char path[256];
    FILE *in;
    size_t capacity = 64;
    int label;
    snprintf(path, sizeof path, "tests/data/%s.csv", name);
    in = fopen(path, "r");
    if (in == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(2);
    }
    d.x = malloc(capacity * features * sizeof *d.x);
    d.y = malloc(capacity * sizeof *d.y);
    while (fscanf(in, "%d", &label) == 1) {
        size_t f;
        if (d.rows == capacity) {
            capacity *= 2;
            d.x = realloc(d.x, capacity * features * sizeof *d.x);
            d.y = realloc(d.y, capacity * sizeof *d.y);
        }
        d.y[d.rows] = (uint16_t)label;
        for (f = 0; f < features; f++) {
            double value;
            if (fscanf(in, ",%lf", &value) != 1) {
                fprintf(stderr, "bad row in %s\n", path);
                exit(2);
            }
            d.x[d.rows * features + f] = (float)value;
        }
        d.rows++;
    }
    fclose(in);
    return d;
}

static sefr_t new_model(uint16_t n, uint16_t k)
{
    sefr_t model;
    sefr_word_t *storage = malloc(SEFR_WORDS(n, k) * sizeof *storage);
    CHECK(sefr_init(&model, n, k, storage, SEFR_WORDS(n, k)) == SEFR_OK);
    return model;
}

static void free_model(sefr_t *model) { free(model->storage); }

static void fit(sefr_t *model, const dataset_t *d, int refine)
{
    size_t i;
    for (i = 0; i < d->rows; i++) {
        CHECK(sefr_learn(model, &d->x[i * d->features], d->y[i]) == SEFR_OK);
    }
    CHECK(sefr_train(model) == SEFR_OK);
    if (refine) {
        CHECK(sefr_begin_refine(model) == SEFR_OK);
        for (i = 0; i < d->rows; i++) {
            CHECK(sefr_refine(model, &d->x[i * d->features], d->y[i]) == SEFR_OK);
        }
        CHECK(sefr_end_refine(model) == SEFR_OK);
    }
}

static size_t hits(const sefr_t *model, const dataset_t *d)
{
    size_t i;
    size_t right = 0;
    for (i = 0; i < d->rows; i++) {
        right += sefr_predict(model, &d->x[i * d->features]) == (int)d->y[i];
    }
    return right;
}

/* Compare with the NumPy reference: weights within 1e-3 of the largest weight,
 * and the same prediction wherever the reference is not close to a tie. */
static void test_reference(void)
{
    FILE *in = fopen("tests/data/reference.txt", "r");
    char name[32];
    char stage[32];
    unsigned k;
    unsigned n;
    if (in == NULL) {
        fprintf(stderr, "cannot open tests/data/reference.txt\n");
        exit(2);
    }
    while (fscanf(in, "%31s %31s %u %u", name, stage, &k, &n) == 4) {
        double *w = malloc((size_t)k * (n + 1) * sizeof *w);
        dataset_t d = load_csv(name, n);
        sefr_t model = new_model((uint16_t)n, (uint16_t)k);
        double scale = 0.0;
        double worst = 0.0;
        size_t i;
        size_t c;
        size_t f;
        size_t clear = 0;
        size_t agree = 0;
        for (i = 0; i < (size_t)k * (n + 1); i++) {
            if (fscanf(in, "%lf", &w[i]) != 1) {
                fprintf(stderr, "bad reference.txt\n");
                exit(2);
            }
        }
        fit(&model, &d, strcmp(stage, "refined") == 0);
        for (c = 0; c < k; c++) {
            for (f = 0; f < n; f++) {
                scale = fmax(scale, fabs(w[c * (n + 1) + f]));
            }
        }
        for (c = 0; c < k; c++) {
            for (f = 0; f < n; f++) {
                double diff = fabs((double)sefr_weight(&model, (uint16_t)c, (uint16_t)f) -
                                   w[c * (n + 1) + f]);
                worst = fmax(worst, diff / scale);
            }
        }
        for (i = 0; i < d.rows; i++) {
            double best = -DBL_MAX;
            double second = -DBL_MAX;
            int want = 0;
            for (c = 0; c < k; c++) {
                double score = w[c * (n + 1) + n];
                for (f = 0; f < n; f++) {
                    score += w[c * (n + 1) + f] * (double)d.x[i * n + f];
                }
                if (score > best) {
                    second = best;
                    best = score;
                    want = (int)c;
                } else if (score > second) {
                    second = score;
                }
            }
            if (best - second > 1e-4 * fabs(best)) {
                clear++;
                agree += sefr_predict(&model, &d.x[i * n]) == want;
            }
        }
        printf("%-6s %-7s weight error %.1e, same prediction %zu of %zu, %zu of %zu right\n",
               name, stage, worst, agree, clear, hits(&model, &d), d.rows);
        CHECK(worst < 1e-3);
        CHECK(agree == clear);
        free_model(&model);
        free(d.x);
        free(d.y);
        free(w);
    }
    fclose(in);
}

static int hex_value(int ch)
{
    if (ch >= '0' && ch <= '9') {
        return ch - '0';
    }
    return ch - 'a' + 10;
}

/* A model saved by the CircuitPython library loads here and predicts the same. */
static void test_circuitpython_bytes(void)
{
    FILE *in = fopen("tests/data/circuitpython_iris.txt", "r");
    dataset_t d = load_csv("iris", 4);
    sefr_t model = new_model(4, 3);
    uint8_t data[SEFR_SAVED_SIZE(4, 3)];
    uint8_t again[SEFR_SAVED_SIZE(4, 3)];
    size_t i;
    size_t same = 0;
    CHECK(in != NULL);
    for (i = 0; i < sizeof data; i++) {
        int hi = fgetc(in);
        int lo = fgetc(in);
        data[i] = (uint8_t)(hex_value(hi) * 16 + hex_value(lo));
    }
    CHECK(sefr_load(&model, data, sizeof data) == SEFR_OK);
    CHECK(sefr_is_trained(&model));
    CHECK(sefr_samples(&model) == 150u);
    for (i = 0; i < d.rows; i++) {
        int want;
        CHECK(fscanf(in, "%d", &want) == 1);
        same += sefr_predict(&model, &d.x[i * 4]) == want;
    }
    printf("CircuitPython iris model: same prediction %zu of %zu\n", same, d.rows);
    CHECK(same == d.rows);
    /* Saving it again gives the same bytes. */
    CHECK(sefr_save(&model, again, sizeof again) == sizeof again);
    CHECK(memcmp(data, again, sizeof data) == 0);
    fclose(in);
    free_model(&model);
    free(d.x);
    free(d.y);
}

static void test_refining_helps_on_iris(void)
{
    dataset_t d = load_csv("iris", 4);
    sefr_t plain = new_model(4, 3);
    sefr_t refined = new_model(4, 3);
    fit(&plain, &d, 0);
    fit(&refined, &d, 1);
    CHECK(hits(&refined, &d) > hits(&plain, &d));
    free_model(&plain);
    free_model(&refined);
    free(d.x);
    free(d.y);
}

static void test_arguments(void)
{
    sefr_word_t storage[SEFR_WORDS(2, 2)];
    sefr_t model;
    float x[2] = {1.0f, 2.0f};
    float bad[2] = {1.0f, NAN};
    float big[2] = {1.0f, INFINITY};
    float scores[2];
    CHECK(sefr_init(&model, 0, 2, storage, SEFR_WORDS(2, 2)) == SEFR_ERR_ARG);
    CHECK(sefr_init(&model, 2, 1, storage, SEFR_WORDS(2, 2)) == SEFR_ERR_ARG);
    CHECK(sefr_init(&model, 2, 2, storage, SEFR_WORDS(2, 2) - 1u) == SEFR_ERR_ARG);
    CHECK(sefr_init(&model, 2, 2, NULL, SEFR_WORDS(2, 2)) == SEFR_ERR_ARG);
    CHECK(sefr_init(&model, 2, 2, storage, SEFR_WORDS(2, 2)) == SEFR_OK);
    CHECK(sefr_learn(&model, x, 2) == SEFR_ERR_ARG);
    CHECK(sefr_learn(&model, bad, 0) == SEFR_ERR_ARG);
    CHECK(sefr_learn(&model, big, 0) == SEFR_ERR_ARG);
    CHECK(sefr_learn(&model, NULL, 0) == SEFR_ERR_ARG);
    CHECK(sefr_samples(&model) == 0u);
    CHECK(sefr_predict(&model, x) == SEFR_ERR_STATE);
    CHECK(sefr_scores(&model, x, scores) == SEFR_ERR_STATE);
    CHECK(sefr_learn(&model, x, 0) == SEFR_OK);
    CHECK(sefr_train(&model) == SEFR_ERR_STATE);
    CHECK(!sefr_is_trained(&model));
    CHECK(sefr_refine(&model, x, 0) == SEFR_ERR_STATE);
    CHECK(sefr_end_refine(&model) == SEFR_ERR_STATE);
}

static void test_missing_class_and_constant_feature(void)
{
    sefr_word_t storage[SEFR_WORDS(2, 3)];
    sefr_t model;
    float x[2];
    float v;
    int seen[3] = {0, 0, 0};
    sefr_init(&model, 2, 3, storage, SEFR_WORDS(2, 3));
    for (v = 0.0f; v < 10.0f; v += 1.0f) {
        x[0] = v;
        x[1] = 7.0f;
        sefr_learn(&model, x, 0);
        x[0] = v + 20.0f;
        sefr_learn(&model, x, 1);
    }
    CHECK(sefr_train(&model) == SEFR_OK);
    CHECK(sefr_bias(&model, 2) == -FLT_MAX);
    CHECK(sefr_weight(&model, 2, 0) == 0.0f);
    CHECK(sefr_weight(&model, 0, 1) == 0.0f);
    CHECK(sefr_weight(&model, 1, 1) == 0.0f);
    for (v = -5.0f; v < 40.0f; v += 0.5f) {
        x[0] = v;
        seen[sefr_predict(&model, x)] = 1;
    }
    CHECK(seen[0] && seen[1] && !seen[2]);
    CHECK(sefr_begin_refine(&model) == SEFR_ERR_STATE);
}

static void test_save_and_load(void)
{
    dataset_t d = load_csv("wine", 13);
    sefr_t model = new_model(13, 3);
    sefr_t copy = new_model(13, 3);
    sefr_t other = new_model(12, 3);
    uint8_t data[SEFR_SAVED_SIZE(13, 3) + 20];
    uint8_t damaged[SEFR_SAVED_SIZE(13, 3)];
    size_t size;
    size_t i;
    size_t same = 0;
    fit(&model, &d, 1);
    CHECK(sefr_save(&model, data, SEFR_SAVED_SIZE(13, 3) - 1u) == 0u);
    size = sefr_save(&model, data, sizeof data);
    CHECK(size == SEFR_SAVED_SIZE(13, 3));
    memset(data + size, 0xff, sizeof data - size);
    CHECK(sefr_load(&copy, data, sizeof data) == SEFR_OK);
    CHECK(sefr_samples(&copy) == sefr_samples(&model));
    for (i = 0; i < d.rows; i++) {
        same += sefr_predict(&copy, &d.x[i * 13]) == sefr_predict(&model, &d.x[i * 13]);
    }
    CHECK(same == d.rows);

    CHECK(sefr_load(&other, data, size) == SEFR_ERR_DATA);
    CHECK(sefr_load(&copy, data, size - 1u) == SEFR_ERR_DATA);
    memset(damaged, 0xff, sizeof damaged);
    CHECK(sefr_load(&copy, damaged, sizeof damaged) == SEFR_ERR_DATA);
    memset(damaged, 0, sizeof damaged);
    CHECK(sefr_load(&copy, damaged, sizeof damaged) == SEFR_ERR_DATA);
    memcpy(damaged, data, sizeof damaged);
    damaged[40] ^= 1u;
    CHECK(sefr_load(&copy, damaged, sizeof damaged) == SEFR_ERR_DATA);
    /* A failed load leaves the model as it was. */
    CHECK(sefr_samples(&copy) == sefr_samples(&model));
    free_model(&model);
    free_model(&copy);
    free_model(&other);
    free(d.x);
    free(d.y);
}

static void test_restored_model_keeps_learning(void)
{
    dataset_t d = load_csv("iris", 4);
    sefr_t straight = new_model(4, 3);
    sefr_t first = new_model(4, 3);
    sefr_t resumed = new_model(4, 3);
    uint8_t data[SEFR_SAVED_SIZE(4, 3)];
    size_t i;
    size_t c;
    size_t f;
    size_t same = 0;
    for (i = 0; i < d.rows; i++) {
        sefr_learn(&straight, &d.x[i * 4], d.y[i]);
        sefr_learn(i % 2 == 0 ? &first : &resumed, &d.x[i * 4], d.y[i]);
    }
    sefr_train(&straight);
    sefr_save(&first, data, sizeof data);
    /* Load the even rows into a model that already learned the odd ones: the
     * load replaces them, so learn the odd ones again afterwards. */
    sefr_load(&resumed, data, sizeof data);
    for (i = 1; i < d.rows; i += 2) {
        sefr_learn(&resumed, &d.x[i * 4], d.y[i]);
    }
    CHECK(sefr_train(&resumed) == SEFR_OK);
    for (c = 0; c < 3; c++) {
        for (f = 0; f < 4; f++) {
            float a = sefr_weight(&resumed, (uint16_t)c, (uint16_t)f);
            float b = sefr_weight(&straight, (uint16_t)c, (uint16_t)f);
            CHECK(fabsf(a - b) <= 1e-5f * fabsf(b) + 1e-7f);
        }
    }
    for (i = 0; i < d.rows; i++) {
        same += sefr_predict(&resumed, &d.x[i * 4]) == sefr_predict(&straight, &d.x[i * 4]);
    }
    CHECK(same == d.rows);
    free_model(&straight);
    free_model(&first);
    free_model(&resumed);
    free(d.x);
    free(d.y);
}

static void test_set_model(void)
{
    dataset_t d = load_csv("wine", 13);
    sefr_t model = new_model(13, 3);
    sefr_t copy = new_model(13, 3);
    float w[39];
    float b[3];
    size_t c;
    size_t f;
    size_t i;
    size_t same = 0;
    fit(&model, &d, 0);
    for (c = 0; c < 3; c++) {
        for (f = 0; f < 13; f++) {
            w[c * 13 + f] = sefr_weight(&model, (uint16_t)c, (uint16_t)f);
        }
        b[c] = sefr_bias(&model, (uint16_t)c);
    }
    CHECK(sefr_set_model(&copy, w, b) == SEFR_OK);
    CHECK(sefr_is_trained(&copy));
    for (i = 0; i < d.rows; i++) {
        same += sefr_predict(&copy, &d.x[i * 13]) == sefr_predict(&model, &d.x[i * 13]);
    }
    CHECK(same == d.rows);
    free_model(&model);
    free_model(&copy);
    free(d.x);
    free(d.y);
}

/* The saved sum of one class and feature, read back from saved bytes. */
static float saved_sum(const uint8_t *data, size_t n, size_t k, size_t index)
{
    size_t offset = 10u + 4u * k + 8u * n + 4u * index;
    sefr_word_t word;
    word.u = (uint32_t)data[offset] | ((uint32_t)data[offset + 1] << 8) |
             ((uint32_t)data[offset + 2] << 16) | ((uint32_t)data[offset + 3] << 24);
    return word.f;
}

static void test_long_sessions_do_not_drift(void)
{
    sefr_word_t storage[SEFR_WORDS(1, 2)];
    sefr_t model;
    uint8_t data[SEFR_SAVED_SIZE(1, 2)];
    float x = 0.1f;
    float plain = 0.0f;
    long i;
    sefr_init(&model, 1, 2, storage, SEFR_WORDS(1, 2));
    for (i = 0; i < 2000000L; i++) {
        sefr_learn(&model, &x, 0);
        plain += x;
    }
    sefr_save(&model, data, sizeof data);
    printf("2,000,000 readings of 0.1: mean %.7f with compensation, %.7f without\n",
           (double)(saved_sum(data, 1, 2, 0) / 2000000.0f), (double)(plain / 2000000.0f));
    CHECK(fabs((double)saved_sum(data, 1, 2, 0) / 2000000.0 - 0.1) < 1e-6);
}

/* A second pass over the Iris rows repeated 40,000 times (6 million rows) gives
 * the model of one pass over them. With plain float sums the scatter stops
 * growing long before the end. */
static void test_long_second_pass(void)
{
    dataset_t d = load_csv("iris", 4);
    sefr_t once = new_model(4, 3);
    sefr_t many = new_model(4, 3);
    uint8_t data[SEFR_SAVED_SIZE(4, 3)];
    float largest = 0.0f;
    float worst = 0.0f;
    size_t i;
    long round;
    uint16_t c;
    uint16_t f;
    fit(&once, &d, 0);
    sefr_save(&once, data, sizeof data);
    sefr_load(&many, data, sizeof data);
    CHECK(sefr_begin_refine(&once) == SEFR_OK);
    CHECK(sefr_begin_refine(&many) == SEFR_OK);
    for (i = 0; i < d.rows; i++) {
        sefr_refine(&once, &d.x[i * 4], d.y[i]);
    }
    for (round = 0; round < 40000L; round++) {
        for (i = 0; i < d.rows; i++) {
            sefr_refine(&many, &d.x[i * 4], d.y[i]);
        }
    }
    CHECK(sefr_end_refine(&once) == SEFR_OK);
    CHECK(sefr_end_refine(&many) == SEFR_OK);
    for (c = 0; c < 3; c++) {
        for (f = 0; f < 4; f++) {
            float a = sefr_weight(&once, c, f);
            float b = sefr_weight(&many, c, f);
            largest = fabsf(a) > largest ? fabsf(a) : largest;
            worst = fabsf(a - b) > worst ? fabsf(a - b) : worst;
        }
    }
    printf("second pass over 6,000,000 rows: weights within %.1e of one pass\n",
           (double)(worst / largest));
    /* The solve multiplies rounding differences by the condition number of the
     * scatter, about 3,000 on Iris, and -ffast-math changes the rounding: with
     * GCC on x86-64 this went past 1e-4 while 147 rows stayed right. Plain
     * float sums are 0.33 away. */
    CHECK(worst <= 1e-3f * largest);
    CHECK(hits(&many, &d) == 147u);
    free_model(&once);
    free_model(&many);
    free(d.x);
    free(d.y);
}

/* Three models, each learning every third row, merged into one, give the model
 * that learned all rows. */
static void test_merge(void)
{
    dataset_t d = load_csv("iris", 4);
    sefr_t straight = new_model(4, 3);
    sefr_t parts[3];
    sefr_t merged = new_model(4, 3);
    sefr_t two_classes = new_model(4, 2);
    sefr_t other_size = new_model(3, 3);
    size_t i;
    size_t c;
    size_t f;
    size_t same = 0;
    float worst = 0.0f;
    for (i = 0; i < 3; i++) {
        parts[i] = new_model(4, 3);
    }
    for (i = 0; i < d.rows; i++) {
        sefr_learn(&straight, &d.x[i * 4], d.y[i]);
        sefr_learn(&parts[i % 3], &d.x[i * 4], d.y[i]);
    }
    for (i = 0; i < 3; i++) {
        CHECK(sefr_merge(&merged, &parts[i]) == SEFR_OK);
    }
    CHECK(sefr_samples(&merged) == d.rows);
    CHECK(sefr_train(&straight) == SEFR_OK);
    CHECK(sefr_train(&merged) == SEFR_OK);
    for (c = 0; c < 3; c++) {
        for (f = 0; f < 4; f++) {
            float a = sefr_weight(&merged, (uint16_t)c, (uint16_t)f);
            float b = sefr_weight(&straight, (uint16_t)c, (uint16_t)f);
            worst = fmaxf(worst, fabsf(a - b) / fmaxf(fabsf(b), 1e-3f));
        }
    }
    for (i = 0; i < d.rows; i++) {
        same += sefr_predict(&merged, &d.x[i * 4]) == sefr_predict(&straight, &d.x[i * 4]);
    }
    CHECK(worst < 1e-5f);
    CHECK(same == d.rows);

    /* A model with fewer classes merges into one with more; not the other way. */
    for (i = 0; i < d.rows; i++) {
        if (d.y[i] < 2) {
            sefr_learn(&two_classes, &d.x[i * 4], d.y[i]);
        }
    }
    CHECK(sefr_merge(&parts[0], &two_classes) == SEFR_OK);
    CHECK(sefr_merge(&two_classes, &parts[1]) == SEFR_ERR_ARG);
    CHECK(sefr_merge(&merged, &other_size) == SEFR_ERR_ARG);
    CHECK(sefr_merge(&merged, &merged) == SEFR_ERR_ARG);
    free_model(&straight);
    free_model(&merged);
    free_model(&two_classes);
    free_model(&other_size);
    for (i = 0; i < 3; i++) {
        free_model(&parts[i]);
    }
    free(d.x);
    free(d.y);
}

/* Two copies of a trained model refining on the even and on the odd rows, then
 * merged, give the same model as one second pass over all rows. */
static void test_merge_refine(void)
{
    dataset_t d = load_csv("iris", 4);
    sefr_t straight = new_model(4, 3);
    sefr_t even = new_model(4, 3);
    sefr_t odd = new_model(4, 3);
    sefr_t different = new_model(4, 3);
    uint8_t data[SEFR_SAVED_SIZE(4, 3)];
    size_t i;
    size_t same = 0;
    fit(&straight, &d, 0);
    sefr_save(&straight, data, sizeof data);
    sefr_load(&even, data, sizeof data);
    sefr_load(&odd, data, sizeof data);
    CHECK(sefr_merge_refine(&even, &odd) == SEFR_ERR_STATE);
    CHECK(sefr_begin_refine(&straight) == SEFR_OK);
    CHECK(sefr_begin_refine(&even) == SEFR_OK);
    CHECK(sefr_begin_refine(&odd) == SEFR_OK);
    for (i = 0; i < d.rows; i++) {
        sefr_refine(&straight, &d.x[i * 4], d.y[i]);
        sefr_refine(i % 2 == 0 ? &even : &odd, &d.x[i * 4], d.y[i]);
    }
    /* A model trained on other rows is not a copy. */
    for (i = 0; i < d.rows; i += 2) {
        sefr_learn(&different, &d.x[i * 4], d.y[i]);
    }
    sefr_train(&different);
    sefr_begin_refine(&different);
    CHECK(sefr_merge_refine(&even, &different) == SEFR_ERR_STATE);
    CHECK(sefr_merge_refine(&even, &odd) == SEFR_OK);
    CHECK(sefr_end_refine(&even) == SEFR_OK);
    CHECK(sefr_end_refine(&straight) == SEFR_OK);
    for (i = 0; i < d.rows; i++) {
        same += sefr_predict(&even, &d.x[i * 4]) == sefr_predict(&straight, &d.x[i * 4]);
    }
    CHECK(same == d.rows);
    CHECK(hits(&even, &d) == 147u);
    free_model(&straight);
    free_model(&even);
    free_model(&odd);
    free_model(&different);
    free(d.x);
    free(d.y);
}

static void test_saved_shape(void)
{
    sefr_word_t storage[SEFR_WORDS(13, 4)];
    sefr_t model;
    uint8_t data[SEFR_SAVED_SIZE(13, 4)];
    uint16_t n = 0;
    uint16_t k = 0;
    sefr_init(&model, 13, 4, storage, SEFR_WORDS(13, 4));
    sefr_save(&model, data, sizeof data);
    CHECK(sefr_saved_shape(data, sizeof data, &n, &k) == SEFR_OK);
    CHECK(n == 13 && k == 4);
    CHECK(sefr_saved_shape(data, 9, &n, &k) == SEFR_ERR_DATA);
    data[0] = 'X';
    CHECK(sefr_saved_shape(data, sizeof data, &n, &k) == SEFR_ERR_DATA);
}

static void test_refine_rejects_bad_values(void)
{
    dataset_t d = load_csv("iris", 4);
    sefr_t model = new_model(4, 3);
    float bad[4] = {1.0f, 2.0f, NAN, 4.0f};
    fit(&model, &d, 0);
    CHECK(sefr_begin_refine(&model) == SEFR_OK);
    CHECK(sefr_refine(&model, bad, 0) == SEFR_ERR_ARG);
    free_model(&model);
    free(d.x);
    free(d.y);
}

int main(void)
{
    test_reference();
    test_circuitpython_bytes();
    test_refining_helps_on_iris();
    test_arguments();
    test_missing_class_and_constant_feature();
    test_save_and_load();
    test_restored_model_keeps_learning();
    test_set_model();
    test_long_sessions_do_not_drift();
    test_merge();
    test_merge_refine();
    test_long_second_pass();
    test_saved_shape();
    test_refine_rejects_bad_values();
    printf("%d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}

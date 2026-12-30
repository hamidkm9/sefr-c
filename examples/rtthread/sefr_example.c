/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Hamidreza Keshavarz
 * SPDX-License-Identifier: MIT
 *
 * SEFR shell commands for RT-Thread (msh):
 *
 *   sefr demo                    teach a built-in example and show what it predicts
 *   sefr learn <class> <v1> ...  add one reading of a class
 *   sefr train                   compute the model from the readings so far
 *   sefr predict <v1> ...        the class of a reading, with the score of each class
 *   sefr info                    readings per class and the size of a saved model
 *   sefr save                    print the saved model as hex
 *   sefr reset                   forget everything
 *
 * The number of features and classes come from menuconfig
 * (SEFR_EXAMPLE_FEATURES, SEFR_EXAMPLE_CLASSES).
 */

#include <rtthread.h>

#include "sefr.h"

#ifndef SEFR_EXAMPLE_FEATURES
#define SEFR_EXAMPLE_FEATURES 3
#endif
#ifndef SEFR_EXAMPLE_CLASSES
#define SEFR_EXAMPLE_CLASSES 3
#endif

#define N_FEATURES SEFR_EXAMPLE_FEATURES
#define N_CLASSES SEFR_EXAMPLE_CLASSES

/* "sefr learn <class>" plus one word per feature must fit in one msh command. */
#if defined(FINSH_ARG_MAX) && (N_FEATURES + 3 > FINSH_ARG_MAX)
#error "The SEFR msh example needs SEFR_EXAMPLE_FEATURES + 3 <= FINSH_ARG_MAX; lower one or raise the other in menuconfig"
#endif

static sefr_word_t storage[SEFR_WORDS(N_FEATURES, N_CLASSES)];
static sefr_t model;
static int ready = 0;

static void setup(void)
{
    if (!ready) {
        sefr_init(&model, N_FEATURES, N_CLASSES, storage, SEFR_WORDS(N_FEATURES, N_CLASSES));
        ready = 1;
    }
}

/* A small number parser, so the example does not need strtof from the C library. */
static int parse_number(const char *text, float *out)
{
    float whole = 0.0f;
    float part = 0.0f;
    float divisor = 1.0f;
    int negative = 0;
    int point = 0;
    int digits = 0;
    if (*text == '-' || *text == '+') {
        negative = *text == '-';
        text++;
    }
    for (; *text != '\0'; text++) {
        if (*text >= '0' && *text <= '9') {
            if (point) {
                part = part * 10.0f + (float)(*text - '0');
                divisor *= 10.0f;
            } else {
                whole = whole * 10.0f + (float)(*text - '0');
            }
            digits++;
        } else if (*text == '.' && !point) {
            point = 1;
        } else {
            return -1;
        }
    }
    if (digits == 0) {
        return -1;
    }
    *out = (whole + part / divisor) * (negative ? -1.0f : 1.0f);
    return 0;
}

static int parse_reading(int argc, char **argv, float *features)
{
    int f;
    if (argc != N_FEATURES) {
        rt_kprintf("give %d values\n", N_FEATURES);
        return -1;
    }
    for (f = 0; f < N_FEATURES; f++) {
        if (parse_number(argv[f], &features[f]) != 0) {
            rt_kprintf("not a number: %s\n", argv[f]);
            return -1;
        }
    }
    return 0;
}

/* rt_kprintf has no %f, so print three decimals by hand. */
static void print_number(float value)
{
    long milli;
    if (!(value > -1e6f && value < 1e6f)) {
        rt_kprintf("%s", value < 0.0f ? "-big" : "big");
        return;
    }
    milli = (long)(value * 1000.0f + (value < 0.0f ? -0.5f : 0.5f));
    if (milli < 0) {
        rt_kprintf("-");
        milli = -milli;
    }
    rt_kprintf("%ld.%03ld", milli / 1000, milli % 1000);
}

static void demo(void)
{
    static const char *const names[] = {"cool", "comfortable", "stuffy"};
    /* Temperature in degrees C and relative humidity in percent. */
    static const float readings[][2] = {
        {16.0f, 40.0f}, {17.5f, 45.0f}, {15.0f, 50.0f}, {21.5f, 45.0f}, {22.0f, 50.0f},
        {20.5f, 40.0f}, {26.0f, 70.0f}, {27.5f, 75.0f}, {25.5f, 65.0f},
    };
    static const uint16_t labels[] = {0, 0, 0, 1, 1, 1, 2, 2, 2};
    static const float questions[][2] = {{16.5f, 47.0f}, {21.0f, 48.0f}, {27.0f, 72.0f}};
    static sefr_word_t demo_storage[SEFR_WORDS(2, 3)];
    sefr_t demo_model;
    unsigned i;

    sefr_init(&demo_model, 2, 3, demo_storage, SEFR_WORDS(2, 3));
    for (i = 0; i < sizeof labels / sizeof labels[0]; i++) {
        sefr_learn(&demo_model, readings[i], labels[i]);
    }
    sefr_train(&demo_model);
    for (i = 0; i < 3; i++) {
        print_number(questions[i][0]);
        rt_kprintf(" C, ");
        print_number(questions[i][1]);
        rt_kprintf(" %% is %s\n", names[sefr_predict(&demo_model, questions[i])]);
    }
    rt_kprintf("The model takes %d bytes of RAM and saves in %d bytes\n",
               (int)sizeof demo_storage, (int)SEFR_SAVED_SIZE(2, 3));
}

static void usage(void)
{
    rt_kprintf("sefr demo | learn <class> <%d values> | train | predict <%d values> |"
               " info | save | reset\n",
               N_FEATURES, N_FEATURES);
}

static int sefr_cmd(int argc, char **argv)
{
    float features[N_FEATURES];
    float scores[N_CLASSES];
    float label;
    int best;
    int c;

    setup();
    if (argc < 2) {
        usage();
        return 0;
    }
    if (rt_strcmp(argv[1], "demo") == 0) {
        demo();
    } else if (rt_strcmp(argv[1], "learn") == 0) {
        if (argc < 3 || parse_number(argv[2], &label) != 0 || label < 0.0f ||
            label >= (float)N_CLASSES || label != (float)(int)label) {
            rt_kprintf("the class is a number from 0 to %d\n", N_CLASSES - 1);
            return -1;
        }
        if (parse_reading(argc - 3, argv + 3, features) != 0) {
            return -1;
        }
        sefr_learn(&model, features, (uint16_t)label);
        rt_kprintf("class %d has %d readings\n", (int)label,
                   (int)sefr_count(&model, (uint16_t)label));
    } else if (rt_strcmp(argv[1], "train") == 0) {
        if (sefr_train(&model) != SEFR_OK) {
            rt_kprintf("teach at least two classes first\n");
            return -1;
        }
        rt_kprintf("trained on %d readings\n", (int)sefr_samples(&model));
    } else if (rt_strcmp(argv[1], "predict") == 0) {
        if (parse_reading(argc - 2, argv + 2, features) != 0) {
            return -1;
        }
        best = sefr_scores(&model, features, scores);
        if (best < 0) {
            rt_kprintf("train the model first\n");
            return -1;
        }
        rt_kprintf("class %d (scores", best);
        for (c = 0; c < N_CLASSES; c++) {
            rt_kprintf(" ");
            print_number(scores[c]);
        }
        rt_kprintf(")\n");
    } else if (rt_strcmp(argv[1], "info") == 0) {
        for (c = 0; c < N_CLASSES; c++) {
            rt_kprintf("class %d: %d readings\n", c, (int)sefr_count(&model, (uint16_t)c));
        }
        rt_kprintf("%s; %d bytes of RAM, saves in %d bytes\n",
                   sefr_is_trained(&model) ? "trained" : "not trained", (int)sizeof storage,
                   (int)SEFR_SAVED_SIZE(N_FEATURES, N_CLASSES));
    } else if (rt_strcmp(argv[1], "save") == 0) {
        static uint8_t saved[SEFR_SAVED_SIZE(N_FEATURES, N_CLASSES)];
        rt_size_t size = sefr_save(&model, saved, sizeof saved);
        rt_size_t i;
        for (i = 0; i < size; i++) {
            rt_kprintf("%02x%s", saved[i], (i % 32 == 31 || i + 1 == size) ? "\n" : "");
        }
    } else if (rt_strcmp(argv[1], "reset") == 0) {
        sefr_reset(&model);
        rt_kprintf("forgot everything\n");
    } else {
        usage();
    }
    return 0;
}
MSH_CMD_EXPORT_ALIAS(sefr_cmd, sefr, SEFR on-device classifier: sefr demo);

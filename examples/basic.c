/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Hamidreza Keshavarz
 * SPDX-License-Identifier: MIT
 *
 * Teach SEFR a few readings and ask it about new ones. Plain C, no hardware:
 *     cc -Iinclude src/sefr.c examples/basic.c -lm -o basic && ./basic
 */

#include "sefr.h"

#include <stdio.h>

static const char *const classes[] = {"cool", "comfortable", "stuffy"};

/* Each reading is a temperature in degrees C and a relative humidity in percent. */
static const float readings[][2] = {
    {16.0f, 40.0f}, {17.5f, 45.0f}, {15.0f, 50.0f}, /* cool */
    {21.5f, 45.0f}, {22.0f, 50.0f}, {20.5f, 40.0f}, /* comfortable */
    {26.0f, 70.0f}, {27.5f, 75.0f}, {25.5f, 65.0f}, /* stuffy */
};
static const uint16_t labels[] = {0, 0, 0, 1, 1, 1, 2, 2, 2};

static sefr_word_t storage[SEFR_WORDS(2, 3)];
static sefr_t model;

int main(void)
{
    static const float questions[][2] = {{16.5f, 47.0f}, {21.0f, 48.0f}, {27.0f, 72.0f}};
    uint8_t saved[SEFR_SAVED_SIZE(2, 3)];
    size_t i;

    sefr_init(&model, 2, 3, storage, SEFR_WORDS(2, 3));
    for (i = 0; i < sizeof labels / sizeof labels[0]; i++) {
        sefr_learn(&model, readings[i], labels[i]);
    }
    sefr_train(&model);

    for (i = 0; i < 3; i++) {
        printf("%.1f C, %.0f%% is %s\n", (double)questions[i][0], (double)questions[i][1],
               classes[sefr_predict(&model, questions[i])]);
    }

    /* Save the model, for example to flash, and restore it after a reset. */
    printf("Saved in %u bytes\n", (unsigned)sefr_save(&model, saved, sizeof saved));
    sefr_reset(&model);
    if (sefr_load(&model, saved, sizeof saved) == SEFR_OK) {
        printf("Restored; 21.0 C, 48%% is still %s\n", classes[sefr_predict(&model, questions[1])]);
    }
    return 0;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Hamidreza Keshavarz
 * SPDX-License-Identifier: MIT
 */

#include "sefr.h"

#include <float.h>
#include <math.h>
#include <string.h>

#define SEFR_MAGIC_0 'S'
#define SEFR_MAGIC_1 'E'
#define SEFR_MAGIC_2 'F'
#define SEFR_MAGIC_3 'R'
#define SEFR_FORMAT 1u
#define SEFR_HEADER_SIZE 10u
#define SEFR_FLAG_TRAINED 1u

/*
 * Storage layout, in words, for n features and k classes:
 * sums (k*n), compensation of the sums (k*n), weights (k*n), minimum (n),
 * maximum (n), counts (k), biases (k), class score means (k*k), scatter (k*k),
 * compensation of the scatter diagonal (k), scratch (2*k). The scatter sums sit
 * in its lower triangle and the compensation of those below the diagonal in its
 * upper triangle.
 */
static size_t kn(const sefr_t *m) { return (size_t)m->n_classes * m->n_features; }
static sefr_word_t *sums(const sefr_t *m) { return m->storage; }
static sefr_word_t *lost(const sefr_t *m) { return m->storage + kn(m); }
static sefr_word_t *weights(const sefr_t *m) { return m->storage + 2u * kn(m); }
static sefr_word_t *mins(const sefr_t *m) { return m->storage + 3u * kn(m); }
static sefr_word_t *maxs(const sefr_t *m) { return mins(m) + m->n_features; }
static sefr_word_t *counts(const sefr_t *m) { return maxs(m) + m->n_features; }
static sefr_word_t *biases(const sefr_t *m) { return counts(m) + m->n_classes; }
static sefr_word_t *lda_means(const sefr_t *m) { return biases(m) + m->n_classes; }
static sefr_word_t *scatter(const sefr_t *m)
{
    return lda_means(m) + (size_t)m->n_classes * m->n_classes;
}
static sefr_word_t *scatter_lost_diagonal(const sefr_t *m)
{
    return scatter(m) + (size_t)m->n_classes * m->n_classes;
}
static sefr_word_t *scratch(const sefr_t *m) { return scatter_lost_diagonal(m) + m->n_classes; }

/* The compensation of scatter entry (i, j), for j <= i. */
static sefr_word_t *scatter_lost(const sefr_t *m, size_t i, size_t j)
{
    return i == j ? scatter_lost_diagonal(m) + i : scatter(m) + j * m->n_classes + i;
}

/* The sum of one class and feature, with its compensation folded in. */
static float class_sum(const sefr_t *m, size_t index)
{
    return sums(m)[index].f - lost(m)[index].f;
}

int sefr_init(sefr_t *model, uint16_t n_features, uint16_t n_classes, sefr_word_t *storage,
              size_t words)
{
    if (model == NULL || storage == NULL || n_features < 1u || n_classes < 2u ||
        words < SEFR_WORDS(n_features, n_classes)) {
        return SEFR_ERR_ARG;
    }
    model->n_features = n_features;
    model->n_classes = n_classes;
    model->storage = storage;
    sefr_reset(model);
    return SEFR_OK;
}

void sefr_reset(sefr_t *model)
{
    size_t i;
    size_t total = SEFR_WORDS(model->n_features, model->n_classes);
    for (i = 0; i < total; i++) {
        model->storage[i].f = 0.0f;
    }
    for (i = 0; i < model->n_features; i++) {
        mins(model)[i].f = FLT_MAX;
        maxs(model)[i].f = -FLT_MAX;
    }
    for (i = 0; i < model->n_classes; i++) {
        counts(model)[i].u = 0u;
    }
    model->trained = 0u;
    model->refining = 0u;
    model->lda_count = 0u;
}

/* Reads the bits from memory, so it still works when -ffast-math lets the
 * compiler assume that no float is NaN or infinite. */
static int is_finite(const float *value)
{
    uint32_t bits;
    memcpy(&bits, value, sizeof bits);
    return (bits & 0x7f800000u) != 0x7f800000u;
}

static int all_finite(const float *values, size_t count)
{
    size_t i;
    for (i = 0; i < count; i++) {
        if (!is_finite(&values[i])) {
            return 0;
        }
    }
    return 1;
}

/* Compensated (Kahan) summation, so long sessions do not drift. The volatile
 * steps keep -ffast-math from simplifying the compensation to zero, which it
 * does otherwise. */
static void add_compensated(sefr_word_t *sum, sefr_word_t *comp, float value)
{
    const float add = value - comp->f;
    volatile float total = sum->f + add;
    volatile float grown = total - sum->f;
    comp->f = grown - add;
    sum->f = total;
}

int sefr_learn(sefr_t *model, const float *features, uint16_t label)
{
    size_t f;
    size_t n;
    size_t base;
    if (model == NULL || features == NULL || label >= model->n_classes) {
        return SEFR_ERR_ARG;
    }
    n = model->n_features;
    if (!all_finite(features, n)) {
        return SEFR_ERR_ARG;
    }
    base = (size_t)label * n;
    for (f = 0; f < n; f++) {
        const float value = features[f];
        add_compensated(&sums(model)[base + f], &lost(model)[base + f], value);
        if (value < mins(model)[f].f) {
            mins(model)[f].f = value;
        }
        if (value > maxs(model)[f].f) {
            maxs(model)[f].f = value;
        }
    }
    counts(model)[label].u += 1u;
    return SEFR_OK;
}

static void train_class(sefr_t *m, size_t c, uint32_t total)
{
    const size_t n = m->n_features;
    const size_t k = m->n_classes;
    const uint32_t n_pos = counts(m)[c].u;
    const uint32_t n_neg = total - n_pos;
    sefr_word_t *w = weights(m) + c * n;
    float score_pos = 0.0f;
    float score_neg = 0.0f;
    float offset = 0.0f;
    size_t f;
    size_t h;

    if (n_pos == 0u) {
        for (f = 0; f < n; f++) {
            w[f].f = 0.0f;
        }
        biases(m)[c].f = -FLT_MAX;
        return;
    }
    for (f = 0; f < n; f++) {
        const float low = mins(m)[f].f;
        const float spread = maxs(m)[f].f - low;
        float neg_sum = 0.0f;
        float mean_pos;
        float mean_neg;
        float weight;
        if (!(spread > 0.0f)) {
            w[f].f = 0.0f;
            continue;
        }
        for (h = 0; h < k; h++) {
            if (h != c) {
                neg_sum += class_sum(m, h * n + f);
            }
        }
        mean_pos = (class_sum(m, c * n + f) / (float)n_pos - low) / spread;
        mean_neg = (neg_sum / (float)n_neg - low) / spread;
        weight = (mean_pos - mean_neg) / (mean_pos + mean_neg + 1e-7f);
        score_pos += weight * mean_pos;
        score_neg += weight * mean_neg;
        w[f].f = weight / spread;
        offset += w[f].f * low;
    }
    biases(m)[c].f =
        -(((float)n_neg * score_pos + (float)n_pos * score_neg) / (float)total + offset);
}

int sefr_train(sefr_t *model)
{
    uint32_t total = 0u;
    unsigned present = 0u;
    size_t c;
    if (model == NULL) {
        return SEFR_ERR_ARG;
    }
    for (c = 0; c < model->n_classes; c++) {
        total += counts(model)[c].u;
        present += counts(model)[c].u > 0u ? 1u : 0u;
    }
    model->refining = 0u;
    if (present < 2u) {
        model->trained = 0u;
        return SEFR_ERR_STATE;
    }
    for (c = 0; c < model->n_classes; c++) {
        train_class(model, c, total);
    }
    model->trained = 1u;
    return SEFR_OK;
}

static float class_score(const sefr_t *m, size_t c, const float *features)
{
    const size_t n = m->n_features;
    const sefr_word_t *w = weights(m) + c * n;
    float score = biases(m)[c].f;
    size_t f;
    for (f = 0; f < n; f++) {
        score += w[f].f * features[f];
    }
    return score;
}

int sefr_scores(const sefr_t *model, const float *features, float *scores)
{
    size_t c;
    size_t best = 0;
    if (model == NULL || features == NULL || scores == NULL) {
        return SEFR_ERR_ARG;
    }
    if (!model->trained) {
        return SEFR_ERR_STATE;
    }
    for (c = 0; c < model->n_classes; c++) {
        scores[c] = class_score(model, c, features);
        if (scores[c] > scores[best]) {
            best = c;
        }
    }
    return (int)best;
}

int sefr_predict(const sefr_t *model, const float *features)
{
    size_t c;
    size_t best = 0;
    float best_score = 0.0f;
    if (model == NULL || features == NULL) {
        return SEFR_ERR_ARG;
    }
    if (!model->trained) {
        return SEFR_ERR_STATE;
    }
    for (c = 0; c < model->n_classes; c++) {
        const float score = class_score(model, c, features);
        if (c == 0 || score > best_score) {
            best = c;
            best_score = score;
        }
    }
    return (int)best;
}

int sefr_begin_refine(sefr_t *model)
{
    size_t n;
    size_t k;
    size_t c;
    size_t h;
    size_t f;
    if (model == NULL) {
        return SEFR_ERR_ARG;
    }
    if (!model->trained) {
        return SEFR_ERR_STATE;
    }
    n = model->n_features;
    k = model->n_classes;
    for (c = 0; c < k; c++) {
        if (counts(model)[c].u == 0u) {
            return SEFR_ERR_STATE;
        }
    }
    for (c = 0; c < k; c++) {
        const float inv = 1.0f / (float)counts(model)[c].u;
        for (h = 0; h < k; h++) {
            float score = biases(model)[h].f;
            for (f = 0; f < n; f++) {
                score += weights(model)[h * n + f].f * class_sum(model, c * n + f) * inv;
            }
            lda_means(model)[c * k + h].f = score;
        }
    }
    for (c = 0; c < k * k + k; c++) {
        scatter(model)[c].f = 0.0f; /* and the compensation of the diagonal */
    }
    model->lda_count = 0u;
    model->refining = 1u;
    return SEFR_OK;
}

int sefr_refine(sefr_t *model, const float *features, uint16_t label)
{
    size_t k;
    size_t i;
    size_t j;
    sefr_word_t *residual;
    if (model == NULL || features == NULL || label >= model->n_classes ||
        !all_finite(features, model->n_features)) {
        return SEFR_ERR_ARG;
    }
    if (!model->refining) {
        return SEFR_ERR_STATE;
    }
    k = model->n_classes;
    residual = scratch(model);
    for (i = 0; i < k; i++) {
        residual[i].f = class_score(model, i, features) - lda_means(model)[label * k + i].f;
    }
    for (i = 0; i < k; i++) {
        for (j = 0; j <= i; j++) {
            add_compensated(&scatter(model)[i * k + j], scatter_lost(model, i, j),
                            residual[i].f * residual[j].f);
        }
    }
    model->lda_count += 1u;
    return SEFR_OK;
}

/* Cholesky factor of the lower triangle of the k x k matrix a, in place. */
static int cholesky(sefr_word_t *a, size_t k)
{
    size_t i;
    size_t j;
    size_t p;
    for (j = 0; j < k; j++) {
        float diag = a[j * k + j].f;
        for (p = 0; p < j; p++) {
            diag -= a[j * k + p].f * a[j * k + p].f;
        }
        if (!(diag > 0.0f)) {
            return SEFR_ERR_NUMERIC;
        }
        diag = sqrtf(diag);
        a[j * k + j].f = diag;
        for (i = j + 1; i < k; i++) {
            float value = a[i * k + j].f;
            for (p = 0; p < j; p++) {
                value -= a[i * k + p].f * a[j * k + p].f;
            }
            a[i * k + j].f = value / diag;
        }
    }
    return SEFR_OK;
}

int sefr_end_refine(sefr_t *model)
{
    size_t n;
    size_t k;
    size_t i;
    size_t j;
    size_t c;
    size_t f;
    float trace = 0.0f;
    uint32_t total = 0u;
    sefr_word_t *s;
    sefr_word_t *coef;
    sefr_word_t *new_bias;
    if (model == NULL) {
        return SEFR_ERR_ARG;
    }
    if (!model->refining || model->lda_count == 0u) {
        return SEFR_ERR_STATE;
    }
    model->refining = 0u;
    n = model->n_features;
    k = model->n_classes;
    s = scatter(model);
    for (i = 0; i < k; i++) {
        for (j = 0; j <= i; j++) {
            s[i * k + j].f = (s[i * k + j].f - scatter_lost(model, i, j)->f) / (float)model->lda_count;
        }
        trace += s[i * k + i].f;
    }
    for (i = 0; i < k; i++) {
        s[i * k + i].f += 1e-6f * trace / (float)k + 1e-12f;
    }
    if (cholesky(s, k) != SEFR_OK) {
        return SEFR_ERR_NUMERIC;
    }

    for (c = 0; c < k; c++) {
        total += counts(model)[c].u;
    }
    coef = scratch(model);
    new_bias = scratch(model) + k;
    for (c = 0; c < k; c++) {
        sefr_word_t *mean = lda_means(model) + c * k;
        float bias;
        /* Solve L L^T coef = mean. */
        for (i = 0; i < k; i++) {
            float value = mean[i].f;
            for (j = 0; j < i; j++) {
                value -= s[i * k + j].f * coef[j].f;
            }
            coef[i].f = value / s[i * k + i].f;
        }
        for (i = k; i-- > 0;) {
            float value = coef[i].f;
            for (j = i + 1; j < k; j++) {
                value -= s[j * k + i].f * coef[j].f;
            }
            coef[i].f = value / s[i * k + i].f;
        }
        bias = logf((float)counts(model)[c].u / (float)total);
        for (i = 0; i < k; i++) {
            bias += coef[i].f * (biases(model)[i].f - 0.5f * mean[i].f);
        }
        new_bias[c].f = bias;
        for (i = 0; i < k; i++) {
            mean[i].f = coef[i].f;
        }
    }

    /* New weights: each class mixes the old one-vs-rest weights. */
    for (f = 0; f < n; f++) {
        for (c = 0; c < k; c++) {
            float value = 0.0f;
            for (i = 0; i < k; i++) {
                value += lda_means(model)[c * k + i].f * weights(model)[i * n + f].f;
            }
            coef[c].f = value;
        }
        for (c = 0; c < k; c++) {
            weights(model)[c * n + f].f = coef[c].f;
        }
    }
    for (c = 0; c < k; c++) {
        biases(model)[c].f = new_bias[c].f;
    }
    return SEFR_OK;
}

int sefr_merge(sefr_t *model, const sefr_t *other)
{
    size_t n;
    size_t c;
    size_t f;
    if (model == NULL || other == NULL || model == other ||
        other->n_features != model->n_features || other->n_classes > model->n_classes) {
        return SEFR_ERR_ARG;
    }
    n = model->n_features;
    for (c = 0; c < other->n_classes; c++) {
        for (f = 0; f < n; f++) {
            add_compensated(&sums(model)[c * n + f], &lost(model)[c * n + f],
                            class_sum(other, c * n + f));
        }
        counts(model)[c].u += counts(other)[c].u;
    }
    for (f = 0; f < n; f++) {
        if (mins(other)[f].f < mins(model)[f].f) {
            mins(model)[f].f = mins(other)[f].f;
        }
        if (maxs(other)[f].f > maxs(model)[f].f) {
            maxs(model)[f].f = maxs(other)[f].f;
        }
    }
    model->refining = 0u;
    return SEFR_OK;
}

int sefr_merge_refine(sefr_t *model, const sefr_t *other)
{
    size_t k;
    size_t i;
    if (model == NULL || other == NULL || model == other ||
        other->n_features != model->n_features || other->n_classes != model->n_classes) {
        return SEFR_ERR_ARG;
    }
    if (!model->refining || !other->refining) {
        return SEFR_ERR_STATE;
    }
    k = model->n_classes;
    /* The class score means come from the trained model, so two copies of the
     * same model have exactly the same ones. */
    if (memcmp(lda_means(model), lda_means(other), k * k * sizeof(sefr_word_t)) != 0) {
        return SEFR_ERR_STATE;
    }
    for (i = 0; i < k; i++) {
        size_t j;
        for (j = 0; j <= i; j++) {
            add_compensated(&scatter(model)[i * k + j], scatter_lost(model, i, j),
                            scatter(other)[i * k + j].f - scatter_lost(other, i, j)->f);
        }
    }
    model->lda_count += other->lda_count;
    return SEFR_OK;
}

int sefr_set_model(sefr_t *model, const float *w, const float *b)
{
    size_t i;
    if (model == NULL || w == NULL || b == NULL) {
        return SEFR_ERR_ARG;
    }
    for (i = 0; i < kn(model); i++) {
        weights(model)[i].f = w[i];
    }
    for (i = 0; i < model->n_classes; i++) {
        biases(model)[i].f = b[i];
    }
    model->trained = 1u;
    model->refining = 0u;
    return SEFR_OK;
}

float sefr_weight(const sefr_t *model, uint16_t label, uint16_t feature)
{
    if (model == NULL || label >= model->n_classes || feature >= model->n_features) {
        return 0.0f;
    }
    return weights(model)[(size_t)label * model->n_features + feature].f;
}

float sefr_bias(const sefr_t *model, uint16_t label)
{
    if (model == NULL || label >= model->n_classes) {
        return 0.0f;
    }
    return biases(model)[label].f;
}

uint32_t sefr_count(const sefr_t *model, uint16_t label)
{
    if (model == NULL || label >= model->n_classes) {
        return 0u;
    }
    return counts(model)[label].u;
}

uint32_t sefr_samples(const sefr_t *model)
{
    uint32_t total = 0u;
    size_t c;
    if (model == NULL) {
        return 0u;
    }
    for (c = 0; c < model->n_classes; c++) {
        total += counts(model)[c].u;
    }
    return total;
}

int sefr_is_trained(const sefr_t *model) { return model != NULL && model->trained; }

/* Fletcher-16, the checksum the CircuitPython library uses too. */
static uint16_t checksum(const uint8_t *data, size_t end)
{
    uint32_t a = 0u;
    uint32_t b = 0u;
    size_t i;
    for (i = 0; i < end; i++) {
        a = (a + data[i]) % 255u;
        b = (b + a) % 255u;
    }
    return (uint16_t)((b << 8) | a);
}

static void put_u16(uint8_t *out, uint32_t value)
{
    out[0] = (uint8_t)(value & 0xffu);
    out[1] = (uint8_t)((value >> 8) & 0xffu);
}

static void put_u32(uint8_t *out, uint32_t value)
{
    put_u16(out, value & 0xffffu);
    put_u16(out + 2, value >> 16);
}

static uint32_t get_u16(const uint8_t *in) { return (uint32_t)in[0] | ((uint32_t)in[1] << 8); }

static uint32_t get_u32(const uint8_t *in) { return get_u16(in) | (get_u16(in + 2) << 16); }

static uint8_t *put_floats(uint8_t *out, const sefr_word_t *values, size_t count)
{
    size_t i;
    for (i = 0; i < count; i++) {
        put_u32(out, values[i].u);
        out += 4;
    }
    return out;
}

static const uint8_t *get_floats(const uint8_t *in, sefr_word_t *values, size_t count)
{
    size_t i;
    for (i = 0; i < count; i++) {
        values[i].u = get_u32(in);
        in += 4;
    }
    return in;
}

size_t sefr_save(const sefr_t *model, uint8_t *out, size_t size)
{
    size_t n;
    size_t k;
    size_t i;
    size_t needed;
    uint8_t *p;
    if (model == NULL || out == NULL) {
        return 0u;
    }
    n = model->n_features;
    k = model->n_classes;
    needed = SEFR_SAVED_SIZE(n, k);
    if (size < needed) {
        return 0u;
    }
    out[0] = SEFR_MAGIC_0;
    out[1] = SEFR_MAGIC_1;
    out[2] = SEFR_MAGIC_2;
    out[3] = SEFR_MAGIC_3;
    out[4] = SEFR_FORMAT;
    out[5] = model->trained ? SEFR_FLAG_TRAINED : 0u;
    put_u16(out + 6, (uint32_t)n);
    put_u16(out + 8, (uint32_t)k);
    p = out + SEFR_HEADER_SIZE;
    for (i = 0; i < k; i++) {
        put_u32(p, counts(model)[i].u);
        p += 4;
    }
    p = put_floats(p, mins(model), n);
    p = put_floats(p, maxs(model), n);
    for (i = 0; i < k * n; i++) {
        sefr_word_t folded;
        folded.f = class_sum(model, i);
        p = put_floats(p, &folded, 1);
    }
    p = put_floats(p, weights(model), k * n);
    p = put_floats(p, biases(model), k);
    put_u16(p, checksum(out, needed - 2u));
    return needed;
}

int sefr_saved_shape(const uint8_t *data, size_t size, uint16_t *n_features, uint16_t *n_classes)
{
    if (data == NULL || n_features == NULL || n_classes == NULL) {
        return SEFR_ERR_ARG;
    }
    if (size < SEFR_HEADER_SIZE || data[0] != SEFR_MAGIC_0 || data[1] != SEFR_MAGIC_1 ||
        data[2] != SEFR_MAGIC_2 || data[3] != SEFR_MAGIC_3 || data[4] != SEFR_FORMAT ||
        get_u16(data + 6) < 1u || get_u16(data + 8) < 2u) {
        return SEFR_ERR_DATA;
    }
    *n_features = (uint16_t)get_u16(data + 6);
    *n_classes = (uint16_t)get_u16(data + 8);
    return SEFR_OK;
}

int sefr_load(sefr_t *model, const uint8_t *data, size_t size)
{
    size_t n;
    size_t k;
    size_t i;
    size_t needed;
    const uint8_t *p;
    if (model == NULL || data == NULL) {
        return SEFR_ERR_ARG;
    }
    n = model->n_features;
    k = model->n_classes;
    needed = SEFR_SAVED_SIZE(n, k);
    if (size < SEFR_HEADER_SIZE || data[0] != SEFR_MAGIC_0 || data[1] != SEFR_MAGIC_1 ||
        data[2] != SEFR_MAGIC_2 || data[3] != SEFR_MAGIC_3 || data[4] != SEFR_FORMAT ||
        get_u16(data + 6) != n || get_u16(data + 8) != k || size < needed ||
        get_u16(data + needed - 2u) != checksum(data, needed - 2u)) {
        return SEFR_ERR_DATA;
    }
    sefr_reset(model);
    p = data + SEFR_HEADER_SIZE;
    for (i = 0; i < k; i++) {
        counts(model)[i].u = get_u32(p);
        p += 4;
    }
    p = get_floats(p, mins(model), n);
    p = get_floats(p, maxs(model), n);
    p = get_floats(p, sums(model), k * n);
    p = get_floats(p, weights(model), k * n);
    (void)get_floats(p, biases(model), k);
    model->trained = (data[5] & SEFR_FLAG_TRAINED) ? 1u : 0u;
    return SEFR_OK;
}

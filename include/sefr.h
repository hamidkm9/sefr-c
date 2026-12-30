/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Hamidreza Keshavarz
 * SPDX-License-Identifier: MIT
 *
 * SEFR: a linear classifier that learns on the device in a single pass.
 *
 * Keshavarz, Abadeh, Rawassizadeh. SEFR: A Fast Linear-Time Classifier for
 * Ultra-Low Power Devices. https://arxiv.org/abs/2006.04620
 *
 * Training keeps per-class sums and the range of each feature, so readings can
 * come straight from a sensor and be thrown away. Prediction is one dot product
 * per class. Multiclass problems use one-vs-rest. An optional second pass fits
 * linear discriminant analysis on the class scores, which often helps with three
 * or more classes.
 *
 * Plain C99 with no dynamic memory: the caller provides the storage. Models saved
 * with sefr_save() use the same bytes as the CircuitPython SEFR library.
 */

#ifndef SEFR_H
#define SEFR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SEFR_VERSION "1.0.0"

/* Return codes. Functions that return a class return it as a value >= 0. */
#define SEFR_OK 0
#define SEFR_ERR_ARG (-1)     /* a bad argument: label out of range, NaN, NULL */
#define SEFR_ERR_STATE (-2)   /* not possible yet, for example predicting before training */
#define SEFR_ERR_DATA (-3)    /* saved data that is missing, damaged or of another size */
#define SEFR_ERR_NUMERIC (-4) /* the second pass found degenerate scores */

/* One word of model storage. */
typedef union {
    float f;
    uint32_t u;
} sefr_word_t;

/* Words of storage a model with n features and k classes needs. */
#define SEFR_WORDS(n, k) \
    (3u * (size_t)(k) * (size_t)(n) + 2u * (size_t)(n) + 2u * (size_t)(k) * (size_t)(k) + 4u * (size_t)(k))

/* Bytes sefr_save() writes for a model with n features and k classes. */
#define SEFR_SAVED_SIZE(n, k) \
    (12u + 4u * (size_t)(k) + 4u * (2u * (size_t)(n) + 2u * (size_t)(k) * (size_t)(n) + (size_t)(k)))

typedef struct {
    uint16_t n_features;
    uint16_t n_classes;
    uint8_t trained;
    uint8_t refining;
    uint32_t lda_count;
    sefr_word_t *storage;
} sefr_t;

/*
 * Set up a model in caller-provided storage of at least SEFR_WORDS(n_features,
 * n_classes) words, for example:
 *
 *     static sefr_word_t storage[SEFR_WORDS(4, 3)];
 *     static sefr_t model;
 *     sefr_init(&model, 4, 3, storage, SEFR_WORDS(4, 3));
 *
 * Needs at least one feature and two classes. Returns SEFR_OK or SEFR_ERR_ARG.
 */
int sefr_init(sefr_t *model, uint16_t n_features, uint16_t n_classes, sefr_word_t *storage,
              size_t words);

/* Forget everything learned so far. */
void sefr_reset(sefr_t *model);

/*
 * Add one example: n_features values and its class, from 0 to n_classes - 1.
 * Call sefr_train() afterwards to update the model. Returns SEFR_OK, or
 * SEFR_ERR_ARG for a label out of range or a NaN value, and then learns nothing.
 */
int sefr_learn(sefr_t *model, const float *features, uint16_t label);

/*
 * Compute the model from the examples learned so far. It can be called again
 * after learning more. Returns SEFR_OK, or SEFR_ERR_STATE unless at least two
 * classes have examples.
 */
int sefr_train(sefr_t *model);

/* The class of a reading, or SEFR_ERR_STATE before training. */
int sefr_predict(const sefr_t *model, const float *features);

/*
 * Write one score per class into scores (n_classes values) and return the class
 * with the highest score, or SEFR_ERR_STATE before training.
 */
int sefr_scores(const sefr_t *model, const float *features, float *scores);

/*
 * The optional second pass. After sefr_train(), call sefr_begin_refine(), pass
 * every training example to sefr_refine() again, then call sefr_end_refine().
 * sefr_begin_refine() returns SEFR_ERR_STATE unless the model is trained and
 * every class has examples. sefr_refine() rejects NaN and infinite values with
 * SEFR_ERR_ARG, like sefr_learn().
 */
int sefr_begin_refine(sefr_t *model);
int sefr_refine(sefr_t *model, const float *features, uint16_t label);
int sefr_end_refine(sefr_t *model);

/*
 * Add what another model has learned (its readings per class and the range of
 * each feature), as if this model had learned the same readings. This combines
 * models learned in parallel, on several devices or on different days. Both need
 * the same number of features. Class c of the other model is class c of this
 * one, so the other may have fewer classes but not more. Call sefr_train()
 * afterwards. Returns SEFR_OK or SEFR_ERR_ARG.
 */
int sefr_merge(sefr_t *model, const sefr_t *other);

/*
 * Combine two second passes over different readings, for example run in
 * parallel. Both models must be copies of the same trained model, between
 * sefr_begin_refine() and sefr_end_refine(). Returns SEFR_OK, SEFR_ERR_ARG for
 * models of another size, or SEFR_ERR_STATE if either is not refining or they
 * started from different models.
 */
int sefr_merge_refine(sefr_t *model, const sefr_t *other);

/*
 * Use a model trained elsewhere, for example on a computer: n_classes rows of
 * n_features weights, one row after another, and one bias per class.
 */
int sefr_set_model(sefr_t *model, const float *weights, const float *biases);

float sefr_weight(const sefr_t *model, uint16_t label, uint16_t feature);
float sefr_bias(const sefr_t *model, uint16_t label);
uint32_t sefr_count(const sefr_t *model, uint16_t label);
uint32_t sefr_samples(const sefr_t *model);
int sefr_is_trained(const sefr_t *model);

/*
 * Save everything the model knows, including the sums, so a restored model keeps
 * learning where it left off. out must hold SEFR_SAVED_SIZE(n, k) bytes. Returns
 * the number of bytes written, or 0 if out is too small.
 */
size_t sefr_save(const sefr_t *model, uint8_t *out, size_t size);

/*
 * Restore a model saved with sefr_save() into a model set up with sefr_init() for
 * the same number of features and classes. Extra bytes after the saved model are
 * ignored. Returns SEFR_OK, or SEFR_ERR_DATA if the data is not a saved model, is
 * damaged, or has another size; the model is unchanged then.
 */
int sefr_load(sefr_t *model, const uint8_t *data, size_t size);

/*
 * Read the number of features and classes of a saved model without loading it,
 * for example to set up storage of the right size first. Returns SEFR_OK, or
 * SEFR_ERR_DATA if the data does not start like a saved model.
 */
int sefr_saved_shape(const uint8_t *data, size_t size, uint16_t *n_features, uint16_t *n_classes);

#ifdef __cplusplus
}
#endif

#endif

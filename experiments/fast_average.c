/*
 * A compiled implementation of the exact average of the two operators, for timing it against
 * a plain compiled prediction on the same tree arrays (see fast_average.py and timing.py).
 *
 * Trees are given as flat arrays, concatenated over the trees of an ensemble; node indices are
 * global (each tree's children are offset by the tree's first node). A node is a leaf when its
 * left child is -1. `leaf` holds each node's prediction (a class-1 probability or a value).
 * Records are single precision values, as scikit-learn compares them; thresholds are double.
 *
 * predict_leq: one traversal per record and tree with x <= t, scikit-learn's own rule.
 * predict_avg: the exact average of the package (conditioning_bias.predict_averaged): one
 *   traversal with <=, a record at a threshold (its value equal to the threshold rounded to
 *   single precision) going left, noting the first such node; only records that met one
 *   continue from that node's right child with <, a record at a threshold going right.
 * Both write the mean over the trees.
 */
#include <stdint.h>

static inline int is_tie(float x, double t) { return x == (float)t; }

void predict_leq(const float *X, int64_t n, int64_t p,
                 const int64_t *roots, int64_t n_trees,
                 const int64_t *left, const int64_t *right, const int64_t *feature,
                 const double *threshold, const double *leaf, double *out)
{
    for (int64_t i = 0; i < n; i++) out[i] = 0.0;
    for (int64_t k = 0; k < n_trees; k++) {
        const int64_t root = roots[k];
        for (int64_t i = 0; i < n; i++) {
            const float *x = X + i * p;
            int64_t node = root;
            while (left[node] != -1)
                node = ((double)x[feature[node]] <= threshold[node]) ? left[node] : right[node];
            out[i] += leaf[node];
        }
    }
    for (int64_t i = 0; i < n; i++) out[i] /= (double)n_trees;
}

void predict_avg(const float *X, int64_t n, int64_t p,
                 const int64_t *roots, int64_t n_trees,
                 const int64_t *left, const int64_t *right, const int64_t *feature,
                 const double *threshold, const double *leaf, double *out, int64_t *n_second)
{
    int64_t second = 0;
    for (int64_t i = 0; i < n; i++) out[i] = 0.0;
    for (int64_t k = 0; k < n_trees; k++) {
        const int64_t root = roots[k];
        for (int64_t i = 0; i < n; i++) {
            const float *x = X + i * p;
            int64_t node = root, tie = -1;
            while (left[node] != -1) {
                const float v = x[feature[node]];
                const double t = threshold[node];
                if (is_tie(v, t)) {
                    if (tie < 0) tie = node;
                    node = left[node];
                } else {
                    node = ((double)v <= t) ? left[node] : right[node];
                }
            }
            if (tie < 0) {
                out[i] += leaf[node];
                continue;
            }
            /* the route under < leaves the tie node to the right and continues with < */
            int64_t other = right[tie];
            while (left[other] != -1) {
                const float v = x[feature[other]];
                const double t = threshold[other];
                other = (!is_tie(v, t) && (double)v < t) ? left[other] : right[other];
            }
            out[i] += 0.5 * (leaf[node] + leaf[other]);
            second++;
        }
    }
    for (int64_t i = 0; i < n; i++) out[i] /= (double)n_trees;
    *n_second = second;
}

/* U25. Statistics of a second dimension on several scales, for given tables and for one-dimension simulations.
   Every column of a table is standardised beforehand, so a correlation matrix is Z'Z/n.
   gcc -O3 -march=native -shared -fPIC -o libu25.so u25.c -lm */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define PMAX 64
typedef struct { uint64_t s[4]; double spare; int has; } rng_t;
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t nxt(rng_t *r) { uint64_t *s = r->s, res = rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return res; }
static void seed(rng_t *r, uint64_t x) { for (int i = 0; i < 4; i++) { x += 0x9e3779b97f4a7c15ULL; uint64_t z = x; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; r->s[i] = z ^ (z >> 31); } r->has = 0; }
static inline double unif(rng_t *r) { return ((nxt(r) >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static double gauss(rng_t *r) { if (r->has) { r->has = 0; return r->spare; } double u, v, q; do { u = 2 * unif(r) - 1; v = 2 * unif(r) - 1; q = u * u + v * v; } while (q >= 1 || q == 0); q = sqrt(-2 * log(q) / q); r->spare = v * q; r->has = 1; return u * q; }

/* Jacobi eigenvalues and vectors of a symmetric matrix, columns of V, not sorted */
static void jacobi(double *A, int p, double *w, double *V) {
    for (int i = 0; i < p; i++) for (int j = 0; j < p; j++) V[i * p + j] = i == j;
    for (int sweep = 0; sweep < 60; sweep++) {
        double off = 0; for (int i = 0; i < p; i++) for (int j = i + 1; j < p; j++) off += A[i * p + j] * A[i * p + j];
        if (off < 1e-22) break;
        for (int i = 0; i < p; i++) for (int j = i + 1; j < p; j++) {
            double a = A[i * p + j]; if (fabs(a) < 1e-15) continue;
            double th = (A[j * p + j] - A[i * p + i]) / (2 * a), t = (th >= 0 ? 1 : -1) / (fabs(th) + sqrt(th * th + 1)), c = 1 / sqrt(t * t + 1), s = t * c;
            for (int k = 0; k < p; k++) { double x = A[k * p + i], y = A[k * p + j]; A[k * p + i] = c * x - s * y; A[k * p + j] = s * x + c * y; }
            for (int k = 0; k < p; k++) { double x = A[i * p + k], y = A[j * p + k]; A[i * p + k] = c * x - s * y; A[j * p + k] = s * x + c * y; }
            for (int k = 0; k < p; k++) { double x = V[k * p + i], y = V[k * p + j]; V[k * p + i] = c * x - s * y; V[k * p + j] = s * x + c * y; }
        }
    }
    for (int i = 0; i < p; i++) w[i] = A[i * p + i];
}
static void top2(const double *w, int p, int *a, int *b) { *a = 0; for (int i = 1; i < p; i++) if (w[i] > w[*a]) *a = i; *b = *a == 0; for (int i = 0; i < p; i++) if (i != *a && w[i] > w[*b]) *b = i; }

/* least-squares loadings of one factor on the off-diagonal correlations, by cyclic coordinate descent */
static void onefactor(const double *R, int p, double *l) {
    for (int i = 0; i < p; i++) { double m = 0; for (int j = 0; j < p; j++) if (j != i) m += R[i * p + j]; l[i] = m / (p - 1) > 0 ? sqrt(m / (p - 1)) : 0.1; }
    for (int it = 0; it < 20000; it++) {
        double d = 0, q = 0; for (int i = 0; i < p; i++) q += l[i] * l[i];
        for (int i = 0; i < p; i++) { double x = 0; for (int j = 0; j < p; j++) x += R[i * p + j] * l[j]; x -= R[i * p + i] * l[i]; double den = q - l[i] * l[i], v = x / den; if (v > .9975) v = .9975; if (v < -.9975) v = -.9975; q += v * v - l[i] * l[i]; d = fmax(d, fabs(v - l[i])); l[i] = v; }
        if (d < 1e-10) break;
    }
}

/* Z: S scales x n x p, standardised. out per scale: eig1 share, eig2, curve share, mean |residual|, second eigenvalue of the common part,
   |r| of positions with the first scale, |cosine| of weights with the first scale. v: weights of the second dimension per scale (S x p). */
#define NST 7
static void stats(const double *Z, int S, int n, int p, double *out, double *vout, double *wk) {
    double R[PMAX * PMAX], A[PMAX * PMAX], V[PMAX * PMAX], w[PMAX], l[PMAX], v2[PMAX]; double *b0 = wk, *b = wk + n, *a = wk + 2 * n; static __thread double vref[PMAX];
    for (int s = 0; s < S; s++) {
        const double *Y = Z + (size_t)s * n * p; memset(R, 0, sizeof(double) * p * p);
        for (int i = 0; i < n; i++) for (int j = 0; j < p; j++) { double y = Y[i * p + j]; for (int k = j; k < p; k++) R[j * p + k] += y * Y[i * p + k]; }
        for (int j = 0; j < p; j++) for (int k = j; k < p; k++) R[k * p + j] = R[j * p + k] = R[j * p + k] / n;
        memcpy(A, R, sizeof(double) * p * p); jacobi(A, p, w, V); int i1, i2; top2(w, p, &i1, &i2); double e1 = w[i1], e2 = w[i2]; for (int j = 0; j < p; j++) v2[j] = V[j * p + i2];
        double saa = 0, sa3 = 0, m2 = 0, sbb = 0, sb0 = 0, sbb0 = 0;
        for (int i = 0; i < n; i++) { double x = 0, y = 0; for (int j = 0; j < p; j++) { x += Y[i * p + j] * V[j * p + i1]; y += Y[i * p + j] * v2[j]; } a[i] = x; b[i] = y; saa += x * x; sa3 += x * x * x; sbb += y * y; }
        m2 = saa / n; double qq = 0, qb = 0; for (int i = 0; i < n; i++) { double q = a[i] * a[i] - m2 - a[i] * sa3 / saa; qq += q * q; qb += q * b[i]; }
        onefactor(R, p, l); double mar = 0; memcpy(A, R, sizeof(double) * p * p); for (int j = 0; j < p; j++) { A[j * p + j] = l[j] * l[j]; for (int k = j + 1; k < p; k++) mar += fabs(R[j * p + k] - l[j] * l[k]); }
        jacobi(A, p, w, V); top2(w, p, &i1, &i2);
        if (s == 0) { memcpy(b0, b, sizeof(double) * n); memcpy(vref, v2, sizeof(double) * p); }
        double cs = 0; for (int j = 0; j < p; j++) cs += v2[j] * vref[j]; for (int i = 0; i < n; i++) { sb0 += b[i] * b0[i]; sbb0 += b0[i] * b0[i]; }
        double *o = out + s * NST; o[0] = e1 / p; o[1] = e2; o[2] = qb * qb / (qq * sbb); o[3] = mar / (p * (p - 1) / 2.0); o[4] = w[i2]; o[5] = fabs(sb0) / sqrt(sbb * sbb0); o[6] = fabs(cs); if (vout) memcpy(vout + s * p, v2, sizeof(double) * p);
    }
}
void table_stats(const double *Z, int m, int S, int n, int p, double *out, double *vout) { double *wk = malloc(sizeof(double) * 3 * n); for (int t = 0; t < m; t++) stats(Z + (size_t)t * S * n * p, S, n, p, out + (size_t)t * S * NST, vout ? vout + (size_t)t * S * p : 0, wk); free(wk); }

typedef struct { double v; int i; } pr; static int cmp(const void *a, const void *b) { double x = ((const pr *)a)->v, y = ((const pr *)b)->v; return (x > y) - (x < y); }
/* srt: S scales x p x n, standardised and sorted columns. One ability with loadings lam, normal ability and normal noise. */
void reference(const double *srt, const double *lam, int S, int n, int p, int m, uint64_t sd, double *out) {
    rng_t r; seed(&r, sd); double *Z = malloc(sizeof(double) * S * n * p), *th = malloc(sizeof(double) * n), *wk = malloc(sizeof(double) * 3 * n), u[PMAX]; pr *q = malloc(sizeof(pr) * n);
    for (int j = 0; j < p; j++) u[j] = sqrt(fmax(0, 1 - lam[j] * lam[j]));
    for (int t = 0; t < m; t++) {
        for (int i = 0; i < n; i++) th[i] = gauss(&r);
        for (int j = 0; j < p; j++) { for (int i = 0; i < n; i++) { q[i].v = lam[j] * th[i] + u[j] * gauss(&r); q[i].i = i; } qsort(q, n, sizeof(pr), cmp); for (int s = 0; s < S; s++) { const double *c = srt + ((size_t)s * p + j) * n; double *y = Z + (size_t)s * n * p + j; for (int k = 0; k < n; k++) y[(size_t)q[k].i * p] = c[k]; } }
        stats(Z, S, n, p, out + (size_t)t * S * NST, 0, wk);
    }
    free(Z); free(th); free(wk); free(q);
}

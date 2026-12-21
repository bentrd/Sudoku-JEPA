// Single-board inference for Sudoku-JEPA. All storage is private to one
// WebAssembly instance. The readout never feeds digits back into the network.
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <wasm_simd128.h>

enum {
    CELLS = 81, SLOTS = CELLS * 9, LARGE_W = 192, MAX_W = LARGE_W, MAX_N = SLOTS * MAX_W,
    TINY = 9684, BASE = 79388, LARGE = 994580
};

typedef struct {
    const float *bias;
    // Blocks of 16 output channels, contiguous within each input channel.
    float w[6 * MAX_W * MAX_W];
} Linear;

typedef struct {
    Linear mix;
    const float *scale, *bias;
} Conv;

static _Alignas(16) float file[LARGE];
static int width;
static Conv encoder[3], cell;
static Linear drive, project;
static const float *feedback, *kernel, *keys, *values, *templates, *modulation;
static float residual[CELLS * CELLS];

static uint8_t clues[CELLS], digits[CELLS];
static float gaps[CELLS], motion, variation[SLOTS], total[SLOTS];
static float hidden[MAX_N], previous[MAX_N], memory[MAX_N];
static float input_drive[MAX_N], initial[MAX_N];

// Scratch, reused on each pass.
static float joined[6 * MAX_N], x[MAX_N], proposal[MAX_N], next_memory[MAX_N];
static float z[MAX_N], clean[MAX_N], target[MAX_N], attention[SLOTS];
static float next_total[SLOTS];

float *weights(void) { return file; }
uint8_t *grid(void) { return clues; }
uint8_t *answer(void) { return digits; }
float *margins(void) { return gaps; }
float movement(void) { return sqrtf(motion); }

static const float *pack(Linear *layer, const float *src, int inputs) {
    for (int i = 0; i < width; ++i)
        for (int j = 0; j < inputs; ++j)
            layer->w[(i / 16 * inputs + j) * 16 + i % 16] = src[i * inputs + j];
    layer->bias = src + inputs * width;
    return layer->bias + width;
}

static int distance(int i, int j) {
    return (i != j) + (i / 3 != j / 3);
}

static int unpack(int size) {
    const float *p = file + 12 * width;  // stem weight, bias, symbols
    for (int i = 0; i < 4; ++i) {
        Conv *layer = i < 3 ? encoder + i : &cell;
        p = pack(&layer->mix, p, 6 * width);
        layer->scale = p;
        layer->bias = p + width;
        p += 2 * width;
    }
    p = pack(&drive, p, width);
    p = pack(&project, p, width);
    feedback = p;
    kernel = p + 8;
    keys = p + 11;
    values = keys + CELLS * width;
    p = values + CELLS * width;
    if (size == BASE) {
        memcpy(residual, p, sizeof residual);
        templates = p + CELLS * CELLS;
        modulation = NULL;
        p = templates + CELLS * width;
    } else {
        // Tiny and Large store one coefficient per orbit under board symmetries.
        for (int i = 0; i < CELLS; ++i) {
            for (int j = 0; j < CELLS; ++j) {
                int r = distance(i / 9, j / 9), c = distance(i % 9, j % 9);
                int hi = r > c ? r : c, lo = r > c ? c : r;
                residual[i * CELLS + j] = p[hi * (hi + 1) / 2 + lo];
            }
        }
        templates = keys;
        modulation = p + 6;
        p += 9;
    }
    return p == file + size && kernel[0] > 0 && kernel[1] > 0 && kernel[2] > 0;
}

// SIMD over output channels avoids reordering dot-product terms.
typedef v128_t Vec;
static inline Vec load(const float *p) { return wasm_v128_load(p); }
static inline void store(float *p, Vec v) { wasm_v128_store(p, v); }
static inline Vec add(Vec a, Vec b) { return wasm_f32x4_add(a, b); }
static inline Vec sub(Vec a, Vec b) { return wasm_f32x4_sub(a, b); }
static inline Vec mul(Vec a, Vec b) { return wasm_f32x4_mul(a, b); }
static inline Vec fill(float x) { return wasm_f32x4_splat(x); }
static inline float sum(Vec a) {
    return (wasm_f32x4_extract_lane(a, 0) + wasm_f32x4_extract_lane(a, 1))
         + (wasm_f32x4_extract_lane(a, 2) + wasm_f32x4_extract_lane(a, 3));
}

static float dot(const float *a, const float *b, int n) {
    Vec s = fill(0);
    for (int k = 0; k < n; k += 4) s = add(s, mul(load(a + k), load(b + k)));
    return sum(s);
}

static float squared_distance(const float *a, const float *b, int n) {
    Vec s = fill(0);
    for (int k = 0; k < n; k += 4) {
        Vec d = sub(load(a + k), load(b + k));
        s = add(s, mul(d, d));
    }
    return sum(s);
}

static void linear(const Linear *layer, const float *in, float *out, int inputs) {
    // All 729 slots divide evenly into groups of three.
    for (int j = 0; j < width; j += 16) {
        for (int i = 0; i < SLOTS; i += 3) {
            Vec acc[3][4] = {0};
            const float *w = layer->w + j * inputs;
            for (int k = 0; k < inputs; ++k, w += 16) {
                for (int r = 0; r < 3; ++r) {
                    Vec v = fill(in[(i + r) * inputs + k]);
                    for (int b = 0; b < 4; ++b)
                        acc[r][b] = add(acc[r][b], mul(v, load(w + b * 4)));
                }
            }
            for (int r = 0; r < 3; ++r)
                for (int b = 0; b < 4; ++b)
                    store(out + (i + r) * width + j + b * 4,
                          add(acc[r][b], load(layer->bias + j + b * 4)));
        }
    }
}

static void neighborhoods(const float *h) {
    // Layout [cell][digit][feature]. The two line directions share parameters.
    enum { ROW = 0, COL = 9, BOX = 18, ACROSS = 27, DOWN = 54 };
    static float pools[81 * 9 * MAX_W], digit_pool[CELLS * MAX_W];
    int w = width, d = 9 * w;
    memset(pools, 0, 81 * d * sizeof(float));
    memset(digit_pool, 0, CELLS * w * sizeof(float));
    for (int i = 0; i < CELLS; ++i) {
        int r = i / 9, c = i % 9;
        int ids[] = {ROW + r, COL + c, BOX + r / 3 * 3 + c / 3,
                     ACROSS + r * 3 + c / 3, DOWN + c * 3 + r / 3};
        for (int j = 0; j < 5; ++j) {
            float *p = pools + ids[j] * d;
            for (int k = 0; k < d; ++k) p[k] += h[i * d + k];
        }
        for (int j = 0; j < 9; ++j)
            for (int k = 0; k < w; ++k)
                digit_pool[i * w + k] += h[i * d + j * w + k];
    }
    for (int i = 0; i < 81 * d; ++i) pools[i] /= 3;
    for (int i = 0; i < CELLS * w; ++i) digit_pool[i] /= 3;
    for (int i = 0; i < CELLS; ++i) {
        int r = i / 9, c = i % 9;
        for (int j = 0; j < 9; ++j) {
            float *p = joined + (i * 9 + j) * 6 * w;
            for (int k = 0; k < w; ++k) {
                int q = j * w + k;
                float row = pools[(ROW + r) * d + q];
                float col = pools[(COL + c) * d + q];
                float across = pools[(ACROSS + r * 3 + c / 3) * d + q];
                float down = pools[(DOWN + c * 3 + r / 3) * d + q];
                p[k] = h[i * d + q];
                p[w + k] = (row + col) * 0.5f;
                p[2 * w + k] = fabsf(row - col) * 0.5f;
                p[3 * w + k] = pools[(BOX + r / 3 * 3 + c / 3) * d + q];
                p[4 * w + k] = digit_pool[i * w + k];
                p[5 * w + k] = (across + down) * 0.5f;
            }
        }
    }
}

static void convolution(const Conv *layer, const float *in, float *out) {
    neighborhoods(in);
    linear(&layer->mix, joined, out, 6 * width);
    for (int i = 0; i < SLOTS; ++i) {
        float *y = out + i * width;
        float mean = 0, var = 0;
        for (int k = 0; k < width; ++k) {
            float a = y[k];
            y[k] = a * (1 + erff(a / sqrtf(2))) * 0.5f + in[i * width + k];
            mean += y[k];
        }
        mean /= width;
        for (int k = 0; k < width; ++k) {
            float a = y[k] - mean;
            var += a * a;
        }
        float inv = 1 / sqrtf(var / width + 1e-5f);
        for (int k = 0; k < width; ++k)
            y[k] = (y[k] - mean) * inv * layer->scale[k] + layer->bias[k];
    }
}

static void center(const float *in, float *out, float scale) {
    for (int i = 0; i < CELLS; ++i) {
        for (int k = 0; k < width; ++k) {
            float mean = 0;
            int idx = i * 9 * width + k;
            for (int j = 0; j < 9; ++j) mean += in[idx + j * width];
            for (int j = 0; j < 9; ++j)
                out[idx + j * width] = scale * (in[idx + j * width] - mean / 9);
        }
    }
}

static int readout(void) {
    int d = 9 * width;
    linear(&project, hidden, z, width);
    for (int i = 0; i < CELLS; ++i) {
        float *p = z + i * d;
        float inv = 1 / sqrtf(dot(p, p, d) + 1e-8f);
        for (int k = 0; k < d; ++k) p[k] *= inv;
        float best = -FLT_MAX, second = -FLT_MAX;
        int digit = 0;
        for (int j = 0; j < 9; ++j) {
            float score = dot(p, templates + j * d, d);
            if (!isfinite(score)) return 0;
            if (score > best) {
                second = best;
                best = score;
                digit = j + 1;
            } else if (score > second) {
                second = score;
            }
        }
        digits[i] = clues[i] ? clues[i] : digit;
        gaps[i] = best - second;
    }
    return 1;
}

// Product [81, inner] @ [inner, 9 * width], used by recall.
static void product(const float *a, const float *b, int inner, float *out) {
    int d = 9 * width;
    for (int i = 0; i < CELLS; ++i) {
        for (int j = 0; j < d; j += 16) {
            Vec acc[4] = {0};
            for (int k = 0; k < inner; ++k) {
                Vec factor = fill(a[i * inner + k]);
                for (int t = 0; t < 4; ++t)
                    acc[t] = add(acc[t], mul(factor, load(b + k * d + j + t * 4)));
            }
            for (int t = 0; t < 4; ++t) store(out + i * d + j + t * 4, acc[t]);
        }
    }
}

static float sigmoid(float a) { return 1 / (1 + expf(-a)); }

// z is the normalized projection left by readout at the current pass.
// The soft recall gate sees continuous embeddings only.
static float recall(float *error) {
    int d = 9 * width;
    for (int i = 0; i < CELLS; ++i) {
        float *a = attention + i * 9;
        float high = -FLT_MAX, denom = 0;
        for (int j = 0; j < 9; ++j) {
            a[j] = kernel[2] * dot(z + i * d, keys + j * d, d);
            high = fmaxf(high, a[j]);
        }
        for (int j = 0; j < 9; ++j) {
            a[j] = expf(a[j] - high);
            denom += a[j];
        }
        for (int j = 0; j < 9; ++j) a[j] /= denom;
    }
    product(attention, keys, 9, clean);
    float local = 0, drift = 0;
    for (int i = 0; i < CELLS; ++i) {
        const float *v = clean + i * d;
        local = fmaxf(local, squared_distance(z + i * d, v, d));
        if (modulation && clues[i]) {
            const float *ref = keys + (clues[i] - 1) * d;
            drift = fmaxf(drift, squared_distance(v, ref, d) * dot(ref, ref, d));
        }
    }
    product(residual, clean, CELLS, target);
    float spatial = dot(target, target, CELLS * d);
    *error = (local + spatial + drift) * 0.5f;
    product(attention, values, 9, target);
    return sigmoid(kernel[1] * (logf(kernel[0]) - logf(*error + 1e-8f)));
}

static int ready;

int start(int bytes) {
    ready = 0;
    if (bytes != TINY * 4 && bytes != BASE * 4 && bytes != LARGE * 4) return -1;
    for (int i = 0; i < CELLS; ++i) if (clues[i] > 9) return -2;
    for (int i = 0; i < bytes / 4; ++i) if (!isfinite(file[i])) return -3;
    width = bytes == TINY * 4 ? 16 : bytes == BASE * 4 ? 48 : LARGE_W;
    if (!unpack(bytes / 4)) return -3;

    const float *bias = file + 2 * width, *symbols = bias + width;
    for (int i = 0; i < SLOTS; ++i) {
        int symbol = i % 9, present = clues[i / 9] == symbol + 1;
        int blank = clues[i / 9] == 0;
        for (int k = 0; k < width; ++k) {
            x[i * width + k] = file[2 * k] * present + file[2 * k + 1] * blank
                             + bias[k] + present * symbols[symbol * width + k];
        }
    }
    convolution(encoder, x, hidden);
    convolution(encoder + 1, hidden, x);
    convolution(encoder + 2, x, hidden);
    linear(&drive, hidden, input_drive, width);
    for (int i = 0; i < SLOTS * width; ++i) input_drive[i] *= 0.35f;
    center(hidden, initial, feedback[2]);
    memcpy(previous, hidden, SLOTS * width * sizeof(float));
    memset(memory, 0, SLOTS * width * sizeof(float));
    memset(total, 0, sizeof total);
    memset(variation, 0, sizeof variation);
    motion = 0;
    ready = readout();
    return ready ? 0 : -3;
}

// Tiny and Base broadcast a single accumulator. Large integrates motion at
// each (cell, digit) slot and also receives the continuous recall residual.
static float advance_activity(float error) {
    float global = log1pf(1000 * motion);
    if (width != LARGE_W) {
        next_total[0] = total[0] + feedback[6] * global;
        return next_total[0];
    }
    float activity = 0, residual_term = 0.25f * log1pf(error);
    for (int s = 0; s < SLOTS; ++s) {
        float local = log1pf(1000 * variation[s]);
        next_total[s] = total[s] + feedback[6] * (0.5f * global + 0.5f * local + residual_term);
        activity += next_total[s];
    }
    return activity / SLOTS;
}

static void measure_motion(void) {
    if (width != LARGE_W) {
        int n = SLOTS * width;
        motion = squared_distance(proposal, hidden, n) / n;
        return;
    }
    motion = 0;
    for (int s = 0; s < SLOTS; ++s) {
        int i = s * width;
        variation[s] = squared_distance(proposal + i, hidden + i, width) / width;
        motion += variation[s];
    }
    motion /= SLOTS;
}

// Return 1 on a bitwise repeat of the entire recurrent state, 0 while
// moving, and -1 for numerical failure or an uninitialized instance.
int step(void) {
    if (!ready) return -1;
    ready = 0;
    int n = SLOTS * width;
    size_t bytes = n * sizeof(float);
    int total_count = width == LARGE_W ? SLOTS : 1;
    size_t total_bytes = total_count * sizeof(float);
    const float *f = feedback;
    float error;
    float mix = recall(&error), keep = 1 - mix;
    float activity = advance_activity(error);
    float engage = sigmoid(f[7] + activity);
    float gate = 2 * sigmoid(f[4] + f[5] * (logf(motion + 1e-12f) + 6));
    float shared = modulation ? sinf(modulation[0] * activity) : 0;
    center(hidden, x, 1);
    for (int s = 0; s < SLOTS; ++s) {
        float gain = gate, drive_gain = 1;
        if (modulation) {
            float wave = shared;
            if (width == LARGE_W)
                wave = 0.5f * shared + 0.5f * sinf(modulation[0] * next_total[s]);
            wave *= engage;
            gain *= 1 + modulation[1] * wave;
            drive_gain += modulation[2] * wave;
        }
        for (int i = s * width; i < (s + 1) * width; ++i) {
            float m = tanhf(engage * (f[0] * x[i] + initial[i]) + f[1] * memory[i]);
            next_memory[i] = m;
            x[i] = hidden[i] + drive_gain * input_drive[i] + gain * (engage * f[3] * x[i] + m);
        }
    }
    convolution(&cell, x, proposal);
    for (int s = 0; s < total_count; ++s) {
        next_total[s] *= keep;
        if (!isfinite(next_total[s])) return -1;
    }
    for (int i = 0; i < n; ++i) {
        proposal[i] = keep * proposal[i] + mix * target[i];
        next_memory[i] *= keep;
        if (!isfinite(next_memory[i])) return -1;
    }
    measure_motion();
    if (!isfinite(motion)) return -1;
    int fixed = memcmp(hidden, proposal, bytes) == 0 &&
                memcmp(hidden, previous, bytes) == 0 &&
                memcmp(memory, next_memory, bytes) == 0 &&
                memcmp(total, next_total, total_bytes) == 0;
    memcpy(previous, hidden, bytes);
    memcpy(hidden, proposal, bytes);
    memcpy(memory, next_memory, bytes);
    memcpy(total, next_total, total_bytes);
    ready = readout();
    return ready ? fixed : -1;
}

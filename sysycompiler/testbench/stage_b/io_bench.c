#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*
 * Generic Stage B verification and kernel-only timing driver.
 * Compile with:
 *   -DINPUTS="15,35,7" -DOUTPUT=21
 * Expects compiled SysY/tensor assembly whose entry symbol `main` has been
 * renamed to `tensor_kernel` (or linked directly when DIRECT_MAIN is defined).
 *
 * Protocol:
 * - Reads all input FP32 arrays from stdin ONCE during iteration 0.
 * - Iteration 0 runs tensor_kernel(), verifies output size, writes exact FP32
 *   output to stdout, and saves a copy to verify determinism on repeated runs.
 * - If argv[1] (reps) == 1: measures kernel-only CLOCK_MONOTONIC time between
 *   completion of last getfarray() and entry to putfarray().
 * - If argv[1] (reps) > 1: after iteration 0 writes stdout, executes
 *   tensor_kernel() `reps` times inside one CLOCK_MONOTONIC bracket with
 *   no-op getfarray() (inputs remain immutable in global BSS) and volatile sink
 *   in putfarray(), then asserts the final iteration matches iteration 0
 *   bit-for-bit.
 * - Prints `<avg_kernel_ns> <total_ns> <reps>` to stderr.
 */

extern int tensor_kernel(void);

static const int g_sizes[] = { INPUTS };
static const int g_num_inputs = (int)(sizeof(g_sizes) / sizeof(g_sizes[0]));

static int g_phase = 0;        /* 0 = initial I/O + verify pass, 1 = timed batch */
static int g_read_idx = 0;
static int g_out_seen = 0;
static int g_capture_last = 0;
static int64_t g_single_start = 0;
static int64_t g_single_ns = 0;
static float *g_first_out = NULL;
static volatile float g_sink = 0.0f;

static int64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) exit(70);
    return (int64_t)ts.tv_sec * INT64_C(1000000000) + (int64_t)ts.tv_nsec;
}

int getfarray(float *p) {
    if (g_read_idx >= g_num_inputs) exit(71);
    int count = g_sizes[g_read_idx++];
    if (g_phase == 0) {
        if (fread(p, sizeof(float), (size_t)count, stdin) != (size_t)count) exit(72);
        if (g_read_idx == g_num_inputs) {
            if (fgetc(stdin) != EOF || ferror(stdin)) exit(73);
            g_single_start = now_ns();
        }
    }
    return count;
}

void putfarray(int count, const float *p) {
    if (g_read_idx != g_num_inputs || count != OUTPUT) exit(74);
    if (g_phase == 0) {
        g_single_ns = now_ns() - g_single_start;
        g_first_out = (float *)malloc((size_t)count * sizeof(float));
        if (!g_first_out) exit(75);
        memcpy(g_first_out, p, (size_t)count * sizeof(float));
        if (fwrite(p, sizeof(float), (size_t)count, stdout) != (size_t)count || fflush(stdout)) {
            exit(76);
        }
        g_out_seen = 1;
    } else {
        /* Consume boundary outputs into volatile sink to prevent dead-code elimination. */
        g_sink += p[0] + p[count - 1];
        if (g_capture_last) {
            if (memcmp(g_first_out, p, (size_t)count * sizeof(float)) != 0) {
                fprintf(stderr, "ERROR: repeated execution output mismatch\n");
                exit(77);
            }
        }
    }
}

int main(int argc, char **argv) {
    int reps = (argc > 1) ? atoi(argv[1]) : 1;
    if (reps < 1) reps = 1;

    /* Pass 0: read inputs, verify and emit stdout, and warm up QEMU TCG translation. */
    g_phase = 0;
    g_read_idx = 0;
    g_out_seen = 0;
    if (tensor_kernel() != 0 || !g_out_seen) exit(78);

    /* Timed pass: execute `reps` clean kernel runs (reusing immutable inputs in BSS)
     * and verify final output matches Pass 0 bit-for-bit. */
    g_phase = 1;
    int64_t t0 = now_ns();
    for (int r = 0; r < reps; ++r) {
        g_read_idx = 0;
        g_capture_last = (r == reps - 1);
        if (tensor_kernel() != 0) exit(79);
    }
    int64_t total_ns = now_ns() - t0;
    if (total_ns <= 0) total_ns = 1;
    double avg_ns = (double)total_ns / (double)reps;
    fprintf(stderr, "%.3f %lld %d\n", avg_ns, (long long)total_ns, reps);
    free(g_first_out);
    return 0;
}

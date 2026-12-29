/* Bare-metal adapter for two ESP-NN kernels. The vendor sources are not modified. */
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "common_functions.h"
#include "esp_nn_conv_dispatch_esp32s3.h"

extern void esp_nn_conv_s8_mult8_1x1_esp32s3(
    const int8_t *, uint16_t, uint16_t, uint16_t, int32_t, const int8_t *,
    const int32_t *, int8_t *, uint16_t, uint16_t, uint16_t, int32_t,
    const int32_t *, const int32_t *, int32_t, int32_t, void *, int);

/* Keep hot transpose and requant workspaces in internal RAM. Each core owns
 * its own lane, and the graph guarantees one outstanding convolution per core. */
#define CH 1000
#define SCRATCH (64 * 1024)
typedef struct __attribute__((aligned(16))) {
    int32_t bias[CH], mul[CH], shift[CH];
    uint8_t scratch[SCRATCH];
} workspace_t;
static workspace_t work[2];

static void unpack(workspace_t *w, const uint8_t *packed, size_t channels) {
    for (size_t c = 0; c < channels; ++c) {
        memcpy(&w->bias[c], packed + 12*c, 4);
        memcpy(&w->mul[c], packed + 12*c + 4, 4);
        memcpy(&w->shift[c], packed + 12*c + 8, 4);
    }
}

bool vision_nn_pointwise(unsigned core, unsigned n, unsigned ic, unsigned oc, unsigned row,
    const int8_t *input, int8_t *output, const int8_t *filter, const uint8_t *q,
    int32_t zero, int32_t minval, int32_t maxval) {
    if (core >= 2 || oc > CH || n < 8 || n > UINT16_MAX || ic % 8 || oc % 8 ||
        ((uintptr_t)input & 7) || ((uintptr_t)filter & 15))
        return false;
    const unsigned aligned_n = n & ~7u, tail = n - aligned_n;
    const size_t asm_size = 16*(ic+oc);
    const size_t filter_size = row == ic ? 0 : ((ic * oc + 15u) & ~15u) + 16;
    if (asm_size + filter_size + (tail ? 8*(ic+oc) : 0) > SCRATCH) return false;
    workspace_t *w = &work[core];
    uint8_t *extra = w->scratch + asm_size;
    if (filter_size) {
        for (size_t c = 0; c < oc; ++c) memcpy(extra+c*ic, filter+c*row, ic);
        memset(extra+ic*oc, 0, filter_size-ic*oc);
        filter = (int8_t *)extra;
        extra += filter_size;
    }
    unpack(w, q, oc);
    esp_nn_conv_s8_mult8_1x1_esp32s3(input, aligned_n, 1, ic, 0, filter, w->bias,
        output, aligned_n, 1, oc, zero, w->shift, w->mul, minval, maxval, w->scratch, 0);
    if (tail) {
        int8_t *last_in = (int8_t *)extra, *last_out = last_in+8*ic;
        memcpy(last_in, input+aligned_n*ic, tail*ic);
        memset(last_in+tail*ic, 0, (8-tail)*ic);
        esp_nn_conv_s8_mult8_1x1_esp32s3(last_in, 8, 1, ic, 0, filter, w->bias,
            last_out, 8, 1, oc, zero, w->shift, w->mul, minval, maxval, w->scratch, 1);
        memcpy(output+aligned_n*oc, last_out, tail*oc);
    }
    return true;
}

bool vision_nn_rgb3x3(unsigned core, const unsigned *ihw, const unsigned *ohw,
    const unsigned *shw, unsigned oc, const int8_t *input,
    int8_t *output, const int8_t *filter, const uint8_t *q, int32_t zero,
    int32_t minval, int32_t maxval) {
    const unsigned iw = ihw[1], ow = ohw[1], oh = ohw[0];
    if (core >= 2 || oc > CH || oc % 8 || ow % 8 || ((uintptr_t)filter & 15))
        return false;
    workspace_t *w = &work[core];
    unpack(w, q, oc);
    int8_t patch[8*32] __attribute__((aligned(16))) = {0};
    int table_ready = 0;
    for (unsigned y = 0; y < oh; ++y) {
        for (unsigned x = 0; x < ow; x += 8) {
            for (unsigned k = 0; k < 8; ++k) {
                const int8_t *pixel = input + 3*(y*shw[0]*iw + (x+k)*shw[1]);
                for (unsigned r = 0; r < 3; ++r) {
                    memcpy(patch + k*32 + r*9, pixel + r*iw*3, 9);
                }
            }
            esp_nn_conv_s8_mult8_1x1_esp32s3(patch, 8, 1, 32, 0, filter, w->bias,
                output + (y*ow+x)*oc, 8, 1, oc, zero, w->shift, w->mul,
                minval, maxval, w->scratch, table_ready);
            table_ready = 1;
        }
    }
    return true;
}

bool vision_nn_depthwise(unsigned core, const unsigned *ihw, const unsigned *ohw,
    const unsigned *khw, const unsigned *shw, unsigned ch, const int8_t *input,
    int8_t *output, const int8_t *filter, const uint8_t *q, int32_t zero,
    int32_t minval, int32_t maxval) {
    if (core >= 2 || ch > CH) return false;
    data_dims_t in = { ihw[1], ihw[0], ch, 1 }, out = { ohw[1], ohw[0], ch, 1 };
    data_dims_t filt = { khw[1], khw[0], ch, 1 };
    dw_conv_params_t p = { 0, zero, 1, {shw[1], shw[0]}, {0, 0}, {1, 1}, {minval, maxval} };
    if (esp_nn_dw_s8_kxk_scratch_size_esp32s3(&in, &filt, &out, &p) > SCRATCH)
        return false;
    if (!esp_nn_dw_s8_kxk_eligible_esp32s3(&filt, &in, &p)) {
        /* Upstream conservatively caps arbitrary int8 filters at 31 taps.
         * Its generic loop supports 7x7, but only use it when the actual
         * filter proves that every partial sum fits a signed 20-bit lane. */
        data_dims_t small = {1, 1, ch, 1};
        if (khw[0] != 7 || khw[1] != 7 ||
            !esp_nn_dw_s8_kxk_eligible_esp32s3(&small, &in, &p)) return false;
        for (size_t c = 0; c < ch; ++c) {
            unsigned l1 = 0;
            for (size_t tap = 0; tap < 49; ++tap) {
                int value = filter[tap*ch+c];
                l1 += value < 0 ? -value : value;
            }
            if (l1 > ((1u << 19)-1)/128) return false;
        }
    }
    workspace_t *w = &work[core];
    unpack(w, q, ch);
    quant_data_t quant = { w->shift, w->mul };
    return esp_nn_dw_s8_kxk_esp32s3(&in, input, &filt, filter, w->bias,
        &out, output, &p, &quant, w->scratch);
}

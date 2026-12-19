#ifndef EFFICIENT_MDD_H
#define EFFICIENT_MDD_H
#include <stdint.h>
#define EMDD_FEATURES 160
#define EMDD_CELLS 538
/* Caller-owned; reset at recording boundaries. No heap or runtime library. */
typedef struct {
    uint32_t frames;
    uint32_t next_layer;
    uint32_t flat[EMDD_CELLS];
    float mean[320], variance[320];
    float features[EMDD_FEATURES];
} emdd_state;
void emdd_reset(emdd_state *s);
/* Each layer is contiguous [10,C,H,W] finite float32, post-step membrane potential.
   Full shapes: [10,64,128,160], [10,128,64,80], [10,256,32,40] twice.
   packed=1 accepts [10,4,16,20] twice and [10,4,8,10] twice instead.
   Returns 0 on success, -1 on invalid input, -2 on frame-counter overflow. */
int emdd_extract(emdd_state *s, const float *const layers[4], int packed);
/* Layer streaming: call in order 0,1,2,3, then emdd_score(s->features).
   Reuse one packed input buffer (maximum 51,200 bytes) between calls.
   Frame history advances once at layer 0; all four layers are required. */
int emdd_observe_layer(emdd_state *s, unsigned layer, const float *raw, int packed);
float emdd_score(const float features[EMDD_FEATURES]);
int emdd_run(emdd_state *s, const float *const layers[4], int packed, float *score);
#endif

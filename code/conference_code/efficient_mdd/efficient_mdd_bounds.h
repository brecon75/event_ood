#ifndef EMDD_BOUNDS_H
#define EMDD_BOUNDS_H
/* IEEE float32, round-to-nearest; conservative margins retain the full
   centered calculation near either boundary. No fast-math is required. */
static inline int emdd_patch_lower_reject(const float *p,unsigned w,float g) {
    float d=p[0]-p[2*w+2];
    return d*d>0.045001f*g;
}
static inline int emdd_patch_upper_accept(const float *p,unsigned w,float g) {
    float anchor=p[0],ss=0;unsigned y,x;
    for(y=0;y<3;y++) for(x=0;x<3;x++) {float d=p[y*w+x]-anchor;ss+=d*d;}
    /* Variance <= E[(x-anchor)^2]. 1e-5 covers sum/product rounding;
       2e-12*(anchor^2+ss) covers rounding of the nine-term reference mean. */
    return ss*(1.00001f/9.0f)+2e-12f*(anchor*anchor+ss)<0.0025f*g;
}
#endif

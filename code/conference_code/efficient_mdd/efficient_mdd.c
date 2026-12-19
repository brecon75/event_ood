#include "efficient_mdd.h"
#include "efficient_mdd_bounds.h"
#include <math.h>
#include <string.h>
#ifndef EMDD_REMAINING
#define EMDD_REMAINING 1
#endif
#ifndef EMDD_UNIFORM_FLOOR
#define EMDD_UNIFORM_FLOOR 1
#endif
#ifndef EMDD_SHORT_EQUAL
#define EMDD_SHORT_EQUAL 1
#endif
#ifndef EMDD_FLAT_PATCH
#define EMDD_FLAT_PATCH 0
#endif
#ifndef EMDD_ANCHOR_UPPER
#define EMDD_ANCHOR_UPPER 1
#endif
#ifdef EMDD_PROFILE
uint64_t emdd_work[6]; /* reads, moment cells, full patches, global maps, uniform skips, pair rejects */
#define WORK(I,N) (emdd_work[I]+=(N))
#else
#define WORK(I,N) ((void)0)
#endif

static const unsigned channels[4][4]={{49,11,35,22},{3,57,91,120},{20,250,168,52},{148,33,203,244}};
static const unsigned counts[4]={64,128,256,256};
static const unsigned heights[4]={128,64,32,32}, widths[4]={160,80,40,40};
static const unsigned steps[4]={8,4,4,4};

void emdd_reset(emdd_state *s) { if(s) memset(s,0,sizeof(*s)); }

int emdd_observe_layer(emdd_state *s,unsigned l,const float *raw,int packed) {
    static const unsigned offsets[4]={0,221,442,490};
    unsigned c,y,x,t;
    if(!s || !raw || l>=4 || l!=s->next_layer || (packed!=0 && packed!=1)) return -1;
    if(l==0) {
        if(s->frames==UINT32_MAX) return -2;
        s->frames++;
        memset(s->features,0,sizeof(s->features));
    }
    {
        unsigned h=heights[l]/steps[l],w=widths[l]/steps[l],n=h*w;
        unsigned vh=l<2?15:8,vw=l<2?19:10;
        unsigned patches=(vh-2)*(vw-2),stride=packed?1:steps[l],sw=packed?w:widths[l];
        unsigned plane=packed?n:heights[l]*widths[l],bin=packed?4*n:counts[l]*plane;
        unsigned char flat[221];
        unsigned remaining=patches;
        (void)remaining;
        const uint32_t minimum_flat=s->frames-(s->frames-1)/100;
        memset(flat,1,patches);
        for(c=0;c<4;c++) {
            const float *p=raw+(packed?c:channels[l][c])*plane;
            float sum=0,sumv=0,sumk=0,sumv2=0;
            int same_mu=1,same_var=1;
            for(y=0;y<h;y++) for(x=0;x<w;x++) {
                float v[10],mu,var=0,fourth=0,kurt;
                unsigned pos=y*stride*sw+x*stride,i=y*w+x;
                int equal=1;
                v[0]=p[pos];mu=v[0];
                for(t=1;t<10;t++) {v[t]=p[t*bin+pos];mu+=v[t];
#if EMDD_SHORT_EQUAL
                    equal=equal && v[t]==v[0];
#else
                    equal&=v[t]==v[0];
#endif
                }
                WORK(0,10);
                mu*=0.1f;
                /* Keep sum order; skip only when deviations are exactly zero. */
                if(equal && mu==v[0]) {var=1e-8f;kurt=-3.0f;}
                else {
                    WORK(1,1);
                    for(t=0;t<10;t++) {float d=v[t]-mu,q=d*d;var+=q;fourth+=q*q;}
                    var=fmaxf(var*0.1f,1e-8f);
                    kurt=fourth*0.1f/(var*var)-3.0f;
                }
                s->mean[i]=mu;s->variance[i]=var;
                if(same_mu && mu!=s->mean[0]) same_mu=0;
                if(same_var && var!=s->variance[0]) same_var=0;
                sum+=mu;sumv+=var;sumv2+=var*var;sumk+=kurt;
            }
            s->features[l*12+c]=sum/n;s->features[l*12+4+c]=sumv/n;s->features[l*12+8+c]=sumk/n;
            {float sv=0,m=sum/n;
             for(x=0;x<n;x++){float d=s->mean[x]-m;sv+=d*d;}
             s->features[48+l*8+c]=sv/n;
             s->features[48+l*8+4+c]=sumv*sumv/(n*fmaxf(sumv2,1e-20f));}
            for(t=0;t<2;t++) {
                const float *map=t?s->variance:s->mean;
                float m=0,g=0;unsigned index=0;
#if EMDD_REMAINING
                if(!remaining) break;
#endif
#if EMDD_UNIFORM_FLOOR
                if(t?same_var:same_mu) {
                    float a=0,pv=0,d;unsigned j;
                    for(j=0;j<9;j++) a+=map[0];
                    a/=9.0f;d=map[0]-a;
                    for(j=0;j<9;j++) pv+=d*d;
                    if(pv/9.0f<0.0025f*1e-16f) {WORK(4,1);continue;}
                }
#endif
                WORK(3,1);
                for(y=0;y<vh;y++) for(x=0;x<vw;x++) m+=map[y*w+x];
                m/=vh*vw;
                for(y=0;y<vh;y++) for(x=0;x<vw;x++){float d=map[y*w+x]-m;g+=d*d;}
                g=fmaxf(g/(vh*vw),1e-16f);
                if(t?same_var:same_mu) {
                    /* Evaluate a uniform map once using identical float operations. */
                    float a=0,pv=0,d;unsigned j;
                    for(j=0;j<9;j++) a+=map[0];
                    a/=9.0f;d=map[0]-a;
                    for(j=0;j<9;j++) pv+=d*d;
                    if(pv/9.0f>=0.0025f*g) {memset(flat,0,patches);remaining=0;}
                    WORK(4,1);
                    continue;
                }
                for(y=0;y<vh-2;y++) for(x=0;x<vw-2;x++,index++) {
                    float a=0,v=0;unsigned dy,dx;
                    if(!flat[index]) continue;
                    /* Nine-value variance >= (corner difference)^2/18. */
                    if(emdd_patch_lower_reject(map+y*w+x,w,g)) {flat[index]=0;remaining--;WORK(5,1);continue;}
#if EMDD_ANCHOR_UPPER
                    if(emdd_patch_upper_accept(map+y*w+x,w,g)) continue;
#endif
#if EMDD_FLAT_PATCH
                    {int same=1;float first=map[y*w+x];
                     for(dy=0;dy<3;dy++) for(dx=0;dx<3;dx++) {float q=map[(y+dy)*w+x+dx];a+=q;same&=q==first;}
                     a/=9.0f;
                     if(same && a==first) continue;}
#else
                    for(dy=0;dy<3;dy++) for(dx=0;dx<3;dx++) a+=map[(y+dy)*w+x+dx];
                    a/=9.0f;
#endif
                    WORK(2,1);
                    for(dy=0;dy<3;dy++) for(dx=0;dx<3;dx++){float d=map[(y+dy)*w+x+dx]-a;v+=d*d;}
                    if(v/9.0f>=0.0025f*g) {flat[index]=0;remaining--;}
                }
            }
        }
        {unsigned persistent=0;
         for(x=0;x<patches;x++) {
             uint32_t *count=&s->flat[offsets[l]+x];*count+=flat[x];
             /* count >= n-floor((n-1)/100) is exactly count/n > .99. */
             persistent+=(*count>=minimum_flat);
         }
         s->features[80+l*20+19]=(float)persistent/patches;}
    }
    s->next_layer=(l+1)%4;
    return 0;
}

int emdd_extract(emdd_state *s,const float *const layers[4],int packed) {
    unsigned l;int rc;
    if(!s || !layers || s->next_layer || (packed!=0 && packed!=1)) return -1;
    for(l=0;l<4;l++) if(!layers[l]) return -1;
    for(l=0;l<4;l++) {rc=emdd_observe_layer(s,l,layers[l],packed);if(rc)return rc;}
    return 0;
}

int emdd_run(emdd_state *s,const float *const layers[4],int packed,float *out) {
    int rc;if(!out)return -1;rc=emdd_extract(s,layers,packed);
    if(!rc) *out=emdd_score(s->features);
    return rc;
}

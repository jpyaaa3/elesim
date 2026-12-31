// Each warp projects 16 candidate forces at one foot and horizon stage.
// Four lanes cooperate per sample. The same group handles samples r and r + 8.
// Match XLA's TF32 batched contraction on this particular sm_86 layout.
// CUDA min/max alone would replace a NaN with the other, finite operand.
__device__ float clamp_force(float x, float lo, float hi) {
    if (isnan(x) || isnan(lo) || isnan(hi)) return x + lo + hi;
    return fminf(hi, fmaxf(lo, x));
}

__device__ unsigned tf(float x) {
    unsigned bits;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(x));
    return bits;
}
__device__ float divx(float a,float b) {
    float c;
    asm("div.full.f32 %0,%1,%2;" : "=f"(c) : "f"(a),"f"(b));
    return c;
}
__device__ float scale(float d0,float d1,const float *offsets,const float *limits,int k) {
    float lo=0,hi=1;
    if(k<3) {
        for(int i=0;i<2;i++) {
            float d=i==0?d0:d1, L=limits[2*k+i], bias=offsets[2*k+i];
            if(fabsf(d)>1e-12f) {
                float a=divx(-L-bias,d),b=divx(L-bias,d);
                lo=fmaxf(lo,fminf(a,b));
                hi=fminf(hi,fmaxf(a,b));
            } else if(fabsf(bias)>L) hi=-1;
        }
    }
    for(int i=2;i>=1;i/=2){
        lo=fmaxf(lo,__shfl_xor_sync(0xffffffff,lo,i));
        hi=fminf(hi,__shfl_xor_sync(0xffffffff,hi,i));
    }
    return hi>=lo?fmaxf(0.f,hi):0.f;
}
extern "C" __global__ void kernel(const float *maps,const float *force,const float *loads,
                                  const float *offsets,const float *limits,const float *contacts,
                                  const float *minimum,const float *params,float *out) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int lane=tid%32, k=lane%4, r=lane/4;
    int warp=tid/32, foot=warp%48, idx=((warp/48)*16+r)*48+foot;
    float f0=k<3?force[3*idx+k]:0.f;
    float f1=k<3?force[3*(idx+8*48)+k]:0.f;
    float z0 = clamp_force(__shfl_sync(0xffffffff, f0, 2, 4), minimum[foot], params[1]);
    float z1 = clamp_force(__shfl_sync(0xffffffff, f1, 2, 4), minimum[foot], params[1]);
    float b0=params[0]*z0,b1=params[0]*z1;
    f0=(k==2?z0:clamp_force(f0, -b0, b0))*contacts[foot];
    f1=(k==2?z1:clamp_force(f1, -b1, b1))*contacts[foot];
    unsigned a0=tf(f0*loads[foot]),a1=tf(f1*loads[foot]);
    unsigned b=tf(r<6 && k<3?maps[(foot*6+r)*3+k]:0.f);
    float d0,d1,d2,d3;
    asm("mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
        : "=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3): "r"(a0),"r"(a1),"r"(b),"f"(0.f));
    float s0=scale(d0,d1,offsets+6*foot,limits+6*foot,k);
    float s1=scale(d2,d3,offsets+6*foot,limits+6*foot,k);
    if(k<3) {
        out[3*idx+k]=f0*s0;
        out[3*(idx+8*48)+k]=f1*s1;
    }
}

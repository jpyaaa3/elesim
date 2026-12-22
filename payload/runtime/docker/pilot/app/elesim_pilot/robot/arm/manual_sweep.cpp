// CPU-only clearance test for short, monotone sections of a servo profile.
// Model data is prepared once by predicted_manual.py from the checked URDF.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>

namespace {
using Q = std::array<double, 4>;
using V = std::array<double, 3>;
using Clock = std::chrono::steady_clock;
constexpr int max_links = 64, max_spheres = 1024;

struct Pose {
    double a[3][4];
    V apply(const V& p) const {
        V out{};
        for (int i=0; i<3; ++i)
            out[i] = a[i][3]+a[i][0]*p[0]+a[i][1]*p[1]+a[i][2]*p[2];
        return out;
    }
    Pose compose(const Pose& b) const {
        Pose out{};
        for (int i=0; i<3; ++i) {
            for (int j=0; j<4; ++j)
                for (int k=0; k<3; ++k) out.a[i][j] += a[i][k]*b.a[k][j];
            out.a[i][3] += a[i][3];
        }
        return out;
    }
};
struct Link {
    Pose origin;
    double parent, axis, multiplier, offset;
    V direction;
    double first, count, tracking;
    Q motion;
    Pose local(const Q& q) const {
        if (axis < 0) return origin;
        double x = q[int(axis)]*multiplier+offset;
        Pose move{};
        if (axis == 0) {
            for (int i=0;i<3;++i) {
                move.a[i][i] = 1.;
                move.a[i][3] = direction[i]*x;
            }
        } else {
            const double c=std::cos(x), s=std::sin(x);
            for (int i=0;i<3;++i) {
                int j=(i+1)%3, k=(i+2)%3;
                for (int u=0;u<3;++u) move.a[i][u]=(1-c)*direction[i]*direction[u];
                move.a[i][i]+=c;
                move.a[i][j]-=s*direction[k];
                move.a[i][k]+=s*direction[j];
            }
        }
        return origin.compose(move);
    }
};
struct Sphere { V p; double radius; };
struct Pair { double left, right, gap; Q motion; };
static_assert(sizeof(Link)==26*sizeof(double) && sizeof(Sphere)==4*sizeof(double)
              && sizeof(Pair)==7*sizeof(double));
struct Box {
    V lo,hi;
    double distance2(const V& p) const {
        double result=0;
        for(int i=0;i<3;++i) {
            const double d=std::max({lo[i]-p[i],p[i]-hi[i],0.});
            result+=d*d;
        }
        return result;
    }
    double distance2(const Box& b) const {
        double result=0;
        for(int i=0;i<3;++i) {
            const double d=std::max({lo[i]-b.hi[i],b.lo[i]-hi[i],0.});
            result+=d*d;
        }
        return result;
    }
};
inline double dot(const Q& a, const Q& b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];
}
inline double sq(double x) { return x*x; }
enum Result { clear, floor_hit, body_hit, self_hit, budget, split };

struct Check {
    const Link* links;
    int n;
    const Sphere* spheres;
    const Pair* pairs;
    int npairs;
    const Box* obstacles;
    const Pose& world;
    const Pose* body;
    double margin;
    Clock::time_point deadline;
    double* report;
    Pose fk[max_links]{};
    Box bounds[max_links]{};
    V centers[max_spheres]{};
    int checks=0;
    Q weights{};

    void uncertain(const Q& motion, const Q& span) {
        for(int j=0;j<4;++j) weights[j]=std::max(weights[j],motion[j]*span[j]);
    }
    Result sample(const Q& q, const Q& span) {
        weights={};
        // The first two links are the plate and translating housing.
        for(int i=0;i<n;++i) {
            const auto& l=links[i];
            fk[i] = i==0 ? l.origin : fk[int(l.parent)].compose(l.local(q));
            Box box{{1e9,1e9,1e9},{-1e9,-1e9,-1e9}};
            const double travel=dot(l.motion,span);
            for(int k=int(l.first); k<int(l.first+l.count); ++k) {
                const auto& sphere=spheres[k];
                const V p=centers[k]=fk[i].apply(sphere.p);
                for(int u=0;u<3;++u) {
                    box.lo[u]=std::min(box.lo[u],p[u]-sphere.radius);
                    box.hi[u]=std::max(box.hi[u],p[u]+sphere.radius);
                }
                const double r=sphere.radius+margin+l.tracking;
                const double z=world.apply(p)[2];
                if(z<=r) { report[1]=i; return floor_hit; }
                if(z<=r+travel) uncertain(l.motion,span);
                if(!body || i<2) continue;
                const V b=body->apply(p);
                for(int h=0;h<3;++h) {
                    const double d=obstacles[h].distance2(b);
                    if(d<=sq(r)) { report[1]=i; return body_hit; }
                    if(d<=sq(r+travel)) uncertain(l.motion,span);
                }
            }
            bounds[i]=box;
        }
        if(body) {
            const auto& h=obstacles[3];
            V mid{}, half{};
            for(int i=0;i<3;++i) {
                mid[i]=(h.lo[i]+h.hi[i])*.5;
                half[i]=(h.hi[i]-h.lo[i])*.5;
            }
            mid[0]+=q[0];
            const V p=body->apply(mid);
            Box housing{p,p};
            for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
                const double d=std::abs(body->a[i][j])*half[j];
                housing.lo[i]-=d;
                housing.hi[i]+=d;
            }
            const double r=margin+links[1].tracking;
            for(int i=0;i<3;++i) {
                double d=obstacles[i].distance2(housing);
                if(d<=sq(r)) { report[1]=1; return body_hit; }
                if(d<=sq(r+span[0])) uncertain(links[1].motion,span);
            }
        }
        for(int k=0;k<npairs;++k) {
            if ((k % 16)==0 && Clock::now()>=deadline) return budget;
            const Pair& pair=pairs[k];
            const int a=int(pair.left), b=int(pair.right);
            const double travel=dot(pair.motion,span);
            if(bounds[a].distance2(bounds[b])>sq(pair.gap+travel)) continue;
            const auto& left=links[a];
            const auto& right=links[b];
            bool refine=false;
            for(int i=int(left.first);i<int(left.first+left.count);++i) {
                const double radius=spheres[i].radius+pair.gap;
                if(bounds[b].distance2(centers[i])>sq(radius+travel)) continue;
                for(int j=int(right.first);j<int(right.first+right.count);++j) {
                    const double d=sq(centers[i][0]-centers[j][0])+sq(centers[i][1]-centers[j][1])
                                  +sq(centers[i][2]-centers[j][2]);
                    const double r=radius+spheres[j].radius;
                    if(d<=sq(r)) { report[1]=a; report[2]=b; return self_hit; }
                    if(d<=sq(r+travel)) refine=true;
                }
            }
            if(refine) uncertain(pair.motion,span);
        }
        return *std::max_element(weights.begin(),weights.end())>0 ? split : clear;
    }

    // Each section lies between velocity breakpoints and has constant
    // acceleration. Its exact time midpoint differs from a joint-space lerp.
    Result interval(const Q& a,const Q& b,const Q& deviation,int depth=0) {
        if(++checks>256 || depth>32 || Clock::now()>=deadline) return budget;
        Q mid,span;
        for(int j=0;j<4;++j) {
            report[j+3]=mid[j]=(a[j]+b[j])*.5+deviation[j];
            span[j]=std::max(std::abs(a[j]-mid[j]),std::abs(b[j]-mid[j]));
        }
        const auto result=sample(mid,span);
        if(result!=split) return result;
        Q child=deviation;
        for(double& d:child) d*=.25;
        const auto first=interval(a,mid,child,depth+1);
        return first==clear ? interval(mid,b,child,depth+1) : first;
    }
};
} // namespace

extern "C" int manual_sweep_v2(const Link* links,int n,const Sphere* spheres,
    const Pair* pairs,int npairs,const Box* obstacles,const Pose* world,const Pose* body,
    double margin,const Q* points,int count,double seconds,double* report) {
    if(n<2 || n>max_links || count<3 || count%2==0 || links[n-1].first+links[n-1].count>max_spheres)
        return budget;
    Check check{links,n,spheres,pairs,npairs,obstacles,*world,body,margin,
                Clock::now()+std::chrono::nanoseconds(static_cast<long long>(seconds*1e9)),report};
    Result result=clear;
    for(int i=2;i<count && result==clear;i+=2) {
        Q deviation;
        for(int j=0;j<4;++j)
            deviation[j]=points[i-1][j]-(points[i-2][j]+points[i][j])*.5;
        result=check.interval(points[i-2],points[i],deviation);
    }
    report[0]=check.checks;
    return Clock::now()>=check.deadline ? budget : result;
}

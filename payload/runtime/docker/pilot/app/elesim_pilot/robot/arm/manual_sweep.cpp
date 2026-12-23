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
    double first, count, reserved;  // Reserved in the v4 packed link layout.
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
    double self_margin=0;

    // Negative obstacle IDs: -1 floor, -2..-4 Go2 and -5..-6 plate.
    Result assess(int a,int b,double gap,double travel,double required) {
        if(gap>required) return gap-required>travel ? clear : split;
        report[1]=a; report[2]=b;
        report[7]=gap; report[8]=required;
        if(b==-1) return floor_hit;
        return b<=-2 && b>=-4 ? body_hit : self_hit;
    }

    Sphere part(int link,int k,int slice) const {
        Sphere s{centers[k],spheres[k].radius};
        if(link>=n-2) {
            // Eight 2.5 mm subintervals cover the same continuous stroke.
            for(int u=0;u<3;++u) s.p[u]+=(slice-3.5)*.0025*fk[link].a[u][2];
            s.radius-=.00875;
        }
        return s;
    }

    Result near(int a,int i,int b,int j,double travel) {
        const double required=(b>0 || b<=-5) ? self_margin : margin;
        for(int u=0;u<(a>=n-2?8:1);++u) {
            const auto left=part(a,i,u);
            for(int v=0;v<(b>=n-2?8:1);++v) {
                double gap;
                if(b==-1) {
                    gap=world.apply(left.p)[2]-left.radius;
                } else if(b>0) {
                    const auto right=part(b,j,v);
                    double d2=0;
                    for(int k=0;k<3;++k) d2+=sq(left.p[k]-right.p[k]);
                    gap=std::sqrt(d2)-left.radius-right.radius;
                } else {
                    const V p=b>=-4 ? body->apply(left.p) : left.p;
                    gap=std::sqrt(obstacles[-b-2].distance2(p))-left.radius;
                }
                const auto result=assess(a,b,gap,travel,required);
                if(result!=clear) return result;
            }
        }
        return clear;
    }

    Result mounted(const Q& q,const Q& span) {
        fk[0]=links[0].origin;
        for(int i=1;i<n;++i) {
            const auto& l=links[i];
            fk[i]=fk[int(l.parent)].compose(l.local(q));
            Box box{{1e9,1e9,1e9},{-1e9,-1e9,-1e9}};
            const double travel=dot(l.motion,span);
            for(int k=int(l.first);k<int(l.first+l.count);++k) {
                if(k%64==0 && Clock::now()>=deadline) return budget;
                const auto& s=spheres[k];
                const V p=centers[k]=fk[i].apply(s.p);
                for(int u=0;u<3;++u) {
                    box.lo[u]=std::min(box.lo[u],p[u]-s.radius);
                    box.hi[u]=std::max(box.hi[u],p[u]+s.radius);
                }
                const double r=s.radius+travel;
                if(world.apply(p)[2]<=r+margin) {
                    const auto result=near(i,k,-1,0,travel);
                    if(result!=clear) return result;
                }
                const V point=body->apply(p);
                // Only the housing slides inside the two plate boxes.
                for(int h=0;h<(i==1 ? 3 : 5);++h) {
                    const double pad=h<3 ? margin : self_margin;
                    if(obstacles[h].distance2(h<3 ? point : p)>sq(r+pad)) continue;
                    const auto result=near(i,k,-2-h,0,travel);
                    if(result!=clear) return result;
                }
            }
            bounds[i]=box;
        }
        for(int k=0;k<npairs;++k) {
            if(k%16==0 && Clock::now()>=deadline) return budget;
            const Pair& pair=pairs[k];
            const int a=int(pair.left), b=int(pair.right);
            const double travel=dot(pair.motion,span);
            const double pad=pair.gap+travel;
            if(bounds[a].distance2(bounds[b])>sq(pad)) continue;
            for(int i=int(links[a].first);i<int(links[a].first+links[a].count);++i) {
                if(i%16==0 && Clock::now()>=deadline) return budget;
                const double radius=spheres[i].radius+pad;
                if(bounds[b].distance2(centers[i])>sq(radius)) continue;
                for(int j=int(links[b].first);j<int(links[b].first+links[b].count);++j) {
                    const double d=sq(centers[i][0]-centers[j][0])+sq(centers[i][1]-centers[j][1])
                                  +sq(centers[i][2]-centers[j][2]);
                    if(d>sq(radius+spheres[j].radius)) continue;
                    const auto result=near(a,i,b,j,travel);
                    if(result!=clear) return result;
                }
            }
        }
        return clear;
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
        const auto result=mounted(mid,span);
        if(result!=split) return result;
        // Check the nominal midpoint before bisecting toward a contact
        // boundary. This also gives sliders a useful blocked position.
        if(++checks>256 || Clock::now()>=deadline) return budget;
        const auto at_mid=mounted(mid,Q{});
        if(at_mid!=clear) return at_mid;
        Q child=deviation;
        for(double& d:child) d*=.25;
        const auto first=interval(a,mid,child,depth+1);
        return first==clear ? interval(mid,b,child,depth+1) : first;
    }
};
} // namespace

extern "C" int manual_sweep_v4(const Link* links,int n,const Sphere* spheres,
    const Pair* pairs,int npairs,const Box* obstacles,const Pose* world,const Pose* body,
    double margin,const Q* points,int count,double seconds,double* report,double self_margin) {
    if(!body || n!=16 || count<3 || count%2==0 || links[n-1].first+links[n-1].count>max_spheres)
        return budget;
    Check check{links,n,spheres,pairs,npairs,obstacles,*world,body,margin,
                Clock::now()+std::chrono::nanoseconds(static_cast<long long>(seconds*1e9)),report};
    Result result=clear;
    std::copy_n(points[0].begin(),4,report+3);
    check.self_margin=self_margin;
    for(int h=3;h<5;++h) {
        const auto& box=obstacles[h];
        V bottom;
        for(int j=0;j<3;++j) bottom[j]=world->a[2][j]>=0 ? box.lo[j] : box.hi[j];
        if(check.assess(0,-1,world->apply(bottom)[2],0,margin)) return floor_hit;
    }
    result=check.interval(points[0],points[0],Q{});
    if(result==clear && count==3 && points[0]==points[1] && points[0]==points[2]) {
        report[0]=check.checks;
        return Clock::now()>=check.deadline ? budget : clear;
    }
    if(result==clear) result=check.interval(points[count-1],points[count-1],Q{});
    for(int i=2;i<count && result==clear;i+=2) {
        Q deviation;
        for(int j=0;j<4;++j)
            deviation[j]=points[i-1][j]-(points[i-2][j]+points[i][j])*.5;
        result=check.interval(points[i-2],points[i],deviation);
    }
    report[0]=check.checks;
    return Clock::now()>=check.deadline ? budget : result;
}

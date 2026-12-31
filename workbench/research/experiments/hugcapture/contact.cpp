// D100 reduced model, millimetres and radians. No per-lane mesh construction.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
using namespace std;
struct V {
    double x,y;
    V operator+(V b) const {return {x+b.x,y+b.y};}
    V operator-(V b) const {return {x-b.x,y-b.y};}
    V operator*(double s) const {return {x*s,y*s};}
    double dot(V b) const {return x*b.x+y*b.y;}
    double norm() const {return sqrt(dot(*this));}
    V perp() const {return {-y,x};}
};
struct Polygon {
    vector<V> hull;
    V center{};
    double radius=0;
    void build(vector<V> p){
        sort(p.begin(),p.end(),[](V a,V b){return a.x!=b.x?a.x<b.x:a.y<b.y;});
        for(auto v:p) center=center+v;
        center=center*(1./p.size());
        for(auto v:p) radius=max(radius,(v-center).norm());
        for(int k=0;k<2;k++){
            size_t start=hull.size();
            for(auto v:p){
                while(hull.size()>=start+2){
                    V b=hull.back(),a=hull[hull.size()-2];
                    if((b-a).perp().dot(v-b)>1e-10) break;
                    hull.pop_back();
                }
                hull.push_back(v);
            }
            hull.pop_back();
            reverse(p.begin(),p.end());
        }
    }
    // Signed clearance of a radius-50 disk. Far separations are conservative bounds.
    double gap(V c,V &n)const{
        double bound=(c-center).norm()-radius-50;
        if(bound>25) return bound;
        double best=1e15,plane=-1e15;
        V near{},side{};
        V a=hull.back();
        for(V b:hull){
            V e=b-a,v=c-a;
            double len2=e.dot(e);
            if(len2>1e-16){
                V d=v-e*clamp(v.dot(e)/len2,0.,1.);
                if(d.dot(d)<best){best=d.dot(d);near=d;}
                V out=e.perp()*(-1/sqrt(len2));
                if(v.dot(out)>plane){plane=v.dot(out);side=out;}
            }
            a=b;
        }
        n=plane<=0?side:near*(1/sqrt(best));
        return (plane<=0?plane:sqrt(best))-50;
    }
};
using Slice=array<Polygon,17>;
struct Hit {double d=1e10; V n{},v{}; int id=-1;};
extern "C" void solve(int lanes,int ticks,int stride,int cols,int rigid,const double* mesh,
                      const int* offset,const double* q,const double* xy,double* result){
    vector<Slice> path(ticks);
    for(int t=0;t<ticks;t++) for(int j=0;j<17;j++){
        vector<V> p;
        for(int k=offset[j]; k<offset[j+1]; k++){
            auto a=mesh+2*(offset[17]*t+k);
            p.push_back({a[0],a[1]});
        }
        path[t][j].build(move(p));
    }
    #pragma omp parallel for schedule(static) num_threads(4)
    for(int i=0;i<lanes;i++){
        V initial={xy[2*i],xy[2*i+1]},c=initial,vel{};
        double yaw=0,travel=0,slip=0,early=0,escape=0;
        double plate=1e6,cam=1e6,start=1e6,sweep=1e6,foot=1e6,hip=1e6;
        double pinch=0,support=0,closing=0,vn=0;
        int first=-1,when=-1;
        V normal{};
        double dt=stride*.01;
        for(int t=0;t<ticks;t++){
            const auto& row=path[t];
            Hit h[2],nearest;
            // At lift the projected upright model ceases to apply.
            if(t*stride>750 && q[t*4+1]>-1.00) break;
            for(int j=0;j<17;j++){
                V n{};
                double d=row[j].gap(c,n);
                V v=t?row[j].center-path[t-1][j].center:V{};
                if(!t && j<13) start=min(start,d);
                if(j==13) cam=min(cam,d);
                if(j>=14) plate=min(plate,d);
                if(d<nearest.d) nearest={d,n,v,j};
                if(j<13 && d<h[j>=5].d) h[j>=5]={d,n,v,j};
            }
            if(first<0 && nearest.d<=0){
                first=nearest.id; when=t*stride; normal=nearest.n;
                vn=(nearest.v-vel).dot(normal)/dt;
            }
            if(t*stride<550) early=max(early,(c-initial).norm());
            // Reduced regularized two-contact step. One resultant per segment.
            // Normal compression -> impulse, Coulomb-limited tangent and spin.
            V step=vel*exp(-dt/.045);
            double spin=0,load=0;
            for(auto hit:h)if(hit.d<0){
                double push=-hit.d;
                V tangent=hit.n.perp();
                double rel=(hit.v-step).dot(tangent);
                double friction=clamp(rel/3.,-.5*push,.5*push);
                step=step+hit.n*push+tangent*friction;
                spin-=2*friction/50;
                slip+=abs(rel-3*friction);
                load+=1;
            }
            double brake=.01*9810*dt*dt;
            step=step*(max(0.,1-brake/max(step.norm(),1e-10))/max(1.,load));
            vel=step;
            yaw+=spin/max(1.,load);
            if (!rigid) c=c+step;
            travel+=step.norm();
            escape=max(escape,(c-initial).norm());
            if(t*stride>500){
                double both=-max(h[0].d,h[1].d);
                double oppose=-h[0].n.dot(h[1].n);
                closing=max(closing,oppose);
                pinch=max(pinch,both);
                // Approximate serial angular compliance at a 250 mm lever.
                double force=200./(.25*.25)*.001*max(0.,both);
                support=max(support,2*force*sqrt(max(0.,.25-(1-oppose)/max(.001,1+oppose))));
                sweep=min(sweep,both<0?-both:0.);
                // Foot-level sweep under the rising grip, lever ~0.46 m.
                double tilt=max(0.,q[t*4+1]+M_PI/2);
                if(t*stride>670 && tilt<.56 && q[t*4+1]>=q[t*4-3]){
                    V low=c+V{-460*sin(tilt),0};
                    foot=min(foot,(low-V{-172,198}).norm()-72);
                    hip=min(hip,(c+V{-190*sin(tilt),0}-V{-163,110}).norm()-100);
                }
            }
        }
        double out[]={double(first),double(when),normal.x,normal.y,vn,plate,cam,start,sweep,
                      foot,hip,escape,pinch,support,escape>100?1.:0.,slip,travel,yaw,closing,early};
        if(cols==int(size(out))) copy(begin(out),end(out),result+i*cols);
    }
}

"""Nearest convex combination in six dimensions. Optional Numba for larger maps."""
import numpy as np
try:
    from numba import njit
except ImportError:
    def njit(func):
        return func


@njit
def _project(vertices, n, x, ids, weights, size, point):
    # Fully corrective Frank-Wolfe. Maintain a convex simplex, so an affine
    # correction only needs to solve for <=6 coordinates even with 100s of anchors.
    edges=np.empty((6,6))
    gram=np.empty((6,7))
    alpha=np.empty(7)
    delta=np.empty(6)
    for _ in range(160):
        for d in range(6):
            delta[d]=x[d]-point[d]
        k=-1
        gap=1.e-10+1.e-14*np.dot(delta,delta)
        for j in range(n):
            active=False
            for i in range(size):
                if ids[i]==j:
                    active=True
                    break
            if active:
                continue
            s=0.
            for d in range(6):
                s+=delta[d]*(vertices[j,d]-point[d])
            if s>gap:
                k,gap=j,s
        if k<0:
            return size
        if size==7:
            raise ArithmeticError("full dimensional affine projection failed")
        ids[size]=k
        weights[size]=0.
        size+=1
        for _minor in range(8):
            m=size-1
            for i in range(m):
                for d in range(6):
                    edges[i,d]=vertices[ids[i+1],d]-vertices[ids[0],d]
            # Twice reorthogonalized QR avoids squaring the condition number
            # for thin simplices of nearly collinear payload samples.
            for i in range(m):
                for j in range(i):
                    gram[j,i]=0.
                for sweep in range(2):
                    for j in range(i):
                        inner=0.
                        for d in range(6):
                            inner+=edges[j,d]*edges[i,d]
                        gram[j,i]+=inner
                        for d in range(6):
                            edges[i,d]-=inner*edges[j,d]
                length=0.
                for d in range(6):
                    length+=edges[i,d]**2
                if length<1.e-25:
                    raise ArithmeticError("rank deficient active simplex")
                gram[i,i]=np.sqrt(length)
                gram[i,m]=0.
                for d in range(6):
                    edges[i,d]/=gram[i,i]
                    gram[i,m]+=edges[i,d]*(x[d]-vertices[ids[0],d])
            alpha[0]=1.
            for i in range(m-1,-1,-1):
                a=gram[i,m]
                for j in range(i+1,m):
                    a-=gram[i,j]*alpha[j+1]
                alpha[i+1]=a/gram[i,i]
                alpha[0]-=alpha[i+1]
            step=1.
            for j in range(size):
                if alpha[j]<0.:
                    step=min(step,weights[j]/(weights[j]-alpha[j]))
            count=0
            for j in range(size):
                w=weights[j]+step*(alpha[j]-weights[j])
                if w>1.e-13:
                    ids[count],weights[count]=ids[j],w
                    count+=1
            size=count
            if step==1.:
                break
        for d in range(6):
            a=0.
            for i in range(size):
                a+=weights[i]*vertices[ids[i],d]
            point[d]=a
    raise ArithmeticError("convex projection did not converge")


@njit
def _curve(x, vertices, greedy, counts):
    # Warm start from the old closest point. An inactive new vertex leaves
    # all previous KKT conditions unchanged.
    m=len(x)
    ids=np.zeros((m,7),dtype=np.int32)
    weights=np.zeros((m,7))
    sizes=np.ones(m,dtype=np.int32)
    points=np.empty_like(x)
    distances=np.zeros(m)
    order=np.empty(len(vertices),dtype=np.int64)
    history=np.empty((len(counts),m))
    out=0
    for i in range(m):
        weights[i,0]=1.
        points[i]=vertices[0]
    for j in range(len(vertices)):
        if greedy and j>0:
            order[j]=np.argmax(distances)
            if distances[order[j]]<1.e-14:
                order[j]=order[j-1]
            vertices[j]=x[order[j]]
        for i in range(m):
            gap=0.
            for d in range(6):
                gap+=(vertices[j,d]-points[i,d])*(x[i,d]-points[i,d])
            if j>0 and gap<=1.e-10:
                continue
            if j>0:
                sizes[i]=_project(vertices,j+1,x[i],ids[i],weights[i],sizes[i],points[i])
            dist=0.
            for d in range(6):
                dist+=(points[i,d]-x[i,d])**2
            distances[i]=dist
        if out<len(counts) and j+1==counts[out]:
            history[out]=np.sqrt(distances)
            out+=1
    return history,order


# One equivalent newton of error per 0.20 N m about the body origin.
SCALE=np.array([1.,1.,1.,.2,.2,.2])


def _matrix(x):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or not len(x) or x.shape[1]!=6 or not np.isfinite(x).all():
        raise ValueError("expected finite 6-vectors")
    return np.ascontiguousarray(x/SCALE)


def select(x,n):
    a=_matrix(x)
    first=np.argmin(np.sum((a-a.mean(0))**2,axis=1))
    v=np.empty((n,6))
    v[0]=a[first]
    _,ids=_curve(a,v,True,np.array([n]))
    ids[0]=first
    return ids


def distances(x,anchors,counts):
    if sorted(set(counts))!=list(counts) or not 1<=counts[0]<=counts[-1]<=len(anchors):
        raise ValueError("invalid counts")
    return _curve(_matrix(x),_matrix(anchors),False,np.asarray(counts))[0]


@njit
def _support(v,direction):
    best=-np.inf
    idx=-1
    for i in range(len(v)):
        dot=0.
        for j in range(6):
            dot+=v[i,j]*direction[j]
        if dot>best:
            best=dot
            idx=i
    return idx


@njit
def _sum_dist(x,a,b):
    # Separation oracle for conv(A)+conv(B). No need to materialize K*L pairs.
    out=np.empty(len(x))
    vertices=np.empty((8,6))
    subset=np.empty((7,6))
    w=np.zeros(7)
    active=np.zeros(7,dtype=np.int32)
    for i in range(len(x)):
        vertices[0]=a[0]+b[0]
        point=vertices[0].copy()
        w[0]=1.
        size=1
        for k in range(120):
            delta=x[i]-point
            new=a[_support(a,delta)]+b[_support(b,delta)]
            gap=np.dot(delta,new-point)
            if gap<=2.e-9:
                out[i]=np.sqrt(np.dot(delta,delta))
                break
            vertices[size]=new
            for j in range(size):
                active[j]=j
            size=_project(vertices,size+1,x[i],active,w,size,point)
            for j in range(size):
                subset[j]=vertices[active[j]]
            for j in range(size):
                vertices[j]=subset[j]
        else:
            raise ArithmeticError('joint projection did not converge')
    return out


def sum_distances(x,a,b):
    return _sum_dist(_matrix(x),_matrix(a),_matrix(b))

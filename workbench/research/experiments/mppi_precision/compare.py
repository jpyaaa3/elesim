"""Validate a compiled CUDA scorer using complete, previously captured JAX rounds."""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
import torch


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--explain',action='store_true')
    parser.add_argument('library',type=Path)
    parser.add_argument('data',type=Path)
    options=parser.parse_args()
    ptr=ctypes.c_void_p
    launch=ctypes.CDLL(str(options.library.resolve())).launch
    launch.argtypes=[ctypes.c_int]*3+[ctypes.c_float,ctypes.POINTER(ptr),ptr]
    launch.restype=ctypes.c_int
    counts=dict(scores=0, different=0, finite_different=0, winner_different=0, max_delta=0.)
    oracles = sorted(options.data.glob("solve-*.npz"))
    if len(oracles) != 44:
        raise ValueError(f"Expected 44 captured rounds, found {len(oracles)}")
    for file in oracles:
        with np.load(file) as z:
            inputs=[torch.as_tensor(z[k],device='cuda') for k in [*(f'a{i}' for i in range(15)),'forces']]
            size=len(inputs[-1])
            def run(flags,shape):
                output=torch.empty(shape,device='cuda',dtype=torch.float32)
                args=(*inputs,output)
                pointers=(ptr*len(args))(*(v.data_ptr() for v in args))
                if launch(size,12,flags,.02,pointers,torch.cuda.current_stream().cuda_stream):
                    raise RuntimeError('CUDA scorer launch failed')
                return output.cpu().numpy()
            measured=run(0,(size,))
            original=z['costs']
            finite=np.isfinite(original)&np.isfinite(measured)
            if options.explain and np.any(original!=measured):
                from trajectory import fn, jp, jax
                ct, history=jax.device_get(fn(*(jp.asarray(z[f'a{k}']) for k in range(15)),jp.asarray(z['forces'])))
                truth=run(8,(size,12,20))
                for lane in np.flatnonzero(original!=measured):
                    pos=np.argwhere(truth[lane]!=history[lane])
                    print("MISS",file.stem,lane,"ref_diff",ct[lane]!=original[lane],"first",pos[0].tolist() if len(pos) else None,flush=True)
            counts['scores']+=size
            counts['different']+=int(np.sum(~((original==measured)|(np.isnan(original)&np.isnan(measured)))))
            counts['finite_different']+=int(np.sum(np.isfinite(original)!=np.isfinite(measured)))
            counts['winner_different']+=int(np.argmin(original)!=np.argmin(measured))
            counts['max_delta']=max(counts['max_delta'],float(np.max(abs(measured[finite]-original[finite]),initial=0)))
            if 'applied' in z:
                trace=run(8,(size,12,20))
                ref=np.load(options.data.parent/f"trace-{file.stem.split('-')[1]}.npy")
                for stage in (0,1,2,5,11):
                    print("stage",file.stem,stage,(trace[:,stage]!=ref[:,stage]).sum(axis=0).tolist())
                first=run(4,(size,64))
                for name,start,end in [('x',0,12),('mid',12,24),('resultant',24,27),('torque',27,30),('linear',30,33),('state_cost',33,34),('effort',34,35),('extension',35,36),('invalid',36,37)]:
                    print(file.stem,name,(first[:,start:end]!=z[name].reshape(size,-1)).sum(axis=0).tolist())
    print(json.dumps(counts))
    if any(counts[k] for k in ("different", "finite_different", "winner_different")):
        raise SystemExit(1)


if __name__=='__main__':
    main()

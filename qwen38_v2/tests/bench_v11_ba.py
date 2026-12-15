#!/usr/bin/env python3
"""Compare v11-A norm_into x2 + original full FP16 BA with two fused half calls."""
import argparse
import ctypes as ct
import os
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'patches'))
import v11_dense as b
from bench_v11_quant_layout import nd_cpu, require_identical


def run(torch, npu, args, m, seed):
    torch.manual_seed(seed)
    lib = ct.CDLL(str(args.ba.resolve()))
    fn = lib.launch_dense_v11_ba
    fn.argtypes = [ct.c_void_p]*9 + [ct.c_uint32, ct.c_float]
    half = m//2
    x = torch.randn(m,5120).half().npu()
    r = torch.randn(m,5120).half().npu()
    w = torch.randn(5120).half().npu()
    ba = npu.npu_format_cast((torch.randn(24,5120)*.02).half().npu(), 29)
    if npu.get_npu_format(ba)!=29 or ba.untyped_storage().nbytes()!=32*5120*2:
        raise ValueError('expected NZ BA weight')
    device = x.device
    def call(fused):
        ro = torch.empty_like(x)
        y = torch.empty((m, 32 if fused else 5120),device=device,dtype=x.dtype)
        result = [ro]
        for sl in (slice(0,half),slice(half,m)):
            if not fused:
                q, xs = b.norm_into(torch, x[sl],r[sl],w,ro[sl],y[sl],1e-6)
            else:
                q = b._empty(npu, device, half,5120,torch.int8)
                xs = torch.empty(half,device=device,dtype=torch.float32)
                ptrs=[t.data_ptr() for t in (x[sl],r[sl],w,ro[sl],y[sl],q,xs,ba)]
                rc=fn(int(torch.npu.current_stream().npu_stream),*ptrs,half,1e-6)
                if rc: raise RuntimeError(rc)
            result.extend((q,xs))
        result.append(y[:,:24] if fused else torch.nn.functional.linear(y,ba))
        return result
    ref = call(False)
    got = call(True)
    torch.npu.synchronize()
    for i,(f,g) in enumerate(zip(ref,got,strict=True)):
        u, v = nd_cpu(npu,f), nd_cpu(npu,g)
        try: require_identical(torch,u,v)
        except AssertionError:
            print(f'{i} mismatch {(u != v).sum()} abs={(u.float()-v.float()).abs().max()} ref={u.flatten()[:12]} got={v.flatten()[:12]}')
            raise
    times = {False:[],True:[]}
    for fused in (False,True,True,False):
        for _ in range(4): call(fused)
        torch.npu.synchronize()
        for _ in range(args.rounds):
            start=time.perf_counter_ns()
            out=call(fused)
            torch.npu.synchronize()
            times[fused].append((time.perf_counter_ns()-start)/1000000)
            del out
    a, z = (statistics.median(times[t]) for t in (False,True))
    print(f'BA rows={m} seed={seed} bitwise ABBA_ms={a:.4f}->{z:.4f} save_ms={a-z:.4f}',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('ba',type=Path)
    ap.add_argument('--dense',type=Path,default=Path('/lab/dense2.so'))
    ap.add_argument('--qbm',type=Path,default=Path('/lab/qbm2.so'))
    ap.add_argument('--rows',type=int,choices=[4096,3584],nargs='+',default=[4096,3584])
    ap.add_argument('--seeds',type=int,nargs='+',default=[1207,1208])
    ap.add_argument('--rounds',type=int,default=15)
    args=ap.parse_args()
    os.environ['QWEN38_V11_DENSE_LIB']=str(args.dense.resolve())
    os.environ['QWEN38_V11_QBM_LIB']=str(args.qbm.resolve())
    import torch
    import torch_npu as npu
    torch.set_num_threads(2)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    for m in args.rows:
        for seed in args.seeds:
            run(torch,npu,args,m,seed)

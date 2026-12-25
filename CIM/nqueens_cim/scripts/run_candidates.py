"""Frozen G17 with a learned candidate network, evaluated locally."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nqueens_cim.candidates import (
    train,load_candidate,allowed_mask,frozen_energy,other_edges,candidate_sets,
)
from nqueens_cim.inference import sha256_file
from nqueens_cim.multisize_gibbs import sweep_kernel
from nqueens_cim.multisize_inference import anneal
from nqueens_cim.problem import is_valid_board
from nqueens_cim.training import _atomic_json


def init_workers(n,w,b):
    global N,W,B
    N,W,B=n,w,b


def solve(item):
    index,clues,seed,k,keep=item
    start=perf_counter()
    b=B[keep]+W[np.ix_(keep,clues)].sum(1)
    x,s=anneal(W[np.ix_(keep,keep)],b,[],seed,chains=20,sweeps=100)
    j=int(s.argmin())
    boards=np.zeros((len(x),N*N),np.int8)
    boards[:,keep]=x
    boards[:,clues]=1
    seconds=perf_counter()-start
    const=B[clues].sum()+W[np.ix_(clues,clues)].sum()/2
    full=boards@B+((boards@W)*boards).sum(1)/2
    if not np.allclose(full,s+const,atol=1e-8,rtol=0):
        raise RuntimeError('compressed energy mismatch')
    valid=[bool(is_valid_board(q,N)) for q in boards]
    return dict(case=index,clues=clues,k=k,keep=keep.tolist(),spins=len(keep)+4,
                selected=j,best=np.flatnonzero(boards[j]).tolist(),valid=valid[j],
                hits=sum(valid),single=valid[0],energy=float(full[j]),seconds=seconds)


def evaluate(args):
    if args.mode=='learned' and not args.model:
        raise ValueError('--model is required for learned scores')
    model=load_candidate(args.model,args.checkpoint) if args.model else None
    data=json.loads(args.puzzles.read_text())
    n=data['n']
    w,b=frozen_energy(args.checkpoint,n)
    edges=other_edges(n,w)
    # 給推理端的清单仅含题面与随机数种子。
    cases=[(i,r['clues'],r['seed']) for i,r in enumerate(data['cases']) if len(r['clues'])==args.clues]
    if not cases: raise ValueError('no matching puzzles')
    jobs=[]
    start=perf_counter()
    for i,clues,seed in cases:
        live=allowed_mask(n,w,clues)
        choices=candidate_sets(live,edges,model,args.mode,[args.mask_seed,n,i],args.k)
        jobs.extend((i,clues,seed,k,keep) for k,keep in choices.items())
    prep_seconds=perf_counter()-start
    sweep_kernel()
    if args.workers==1:
        init_workers(n,w,b)
        records=list(map(solve,jobs))
    else:
        with multiprocessing.get_context('fork').Pool(args.workers,initializer=init_workers,initargs=(n,w,b)) as pool:
            records=pool.map(solve,jobs,chunksize=4)
    summary={}
    for k in args.k:
        rows=[r for r in records if r['k']==k]
        spins=[r['spins'] for r in rows]
        summary[k]=dict(total=len(rows),solved=sum(r['valid'] for r in rows),
                        single=sum(r['single'] for r in rows),spins=[min(spins),max(spins)])
    print(args.output,summary,flush=True)
    protocol=dict(n=n,mode=args.mode,clues=args.clues,mask_seed=args.mask_seed,
                  g17=sha256_file(args.checkpoint),candidate=sha256_file(args.model) if args.model else None,
                  cases=sha256(json.dumps(cases).encode()).hexdigest(),chains=20,sweeps=100)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    _atomic_json(dict(protocol=protocol,summary=summary,prep_seconds=prep_seconds,records=records),args.output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=Path('outputs/multi-G17/validation/best.pt'))
    sub=parser.add_subparsers(dest='action',required=True)
    training=sub.add_parser('train')
    training.add_argument('--seed',type=int,default=17)
    training.add_argument('--steps',type=int,default=1000)
    training.add_argument('--output',type=Path,required=True)
    test=sub.add_parser('evaluate')
    test.add_argument('--puzzles',type=Path,default=Path('outputs/multi-G17/test/n30/puzzles.json'))
    test.add_argument('--model',type=Path)
    test.add_argument('--mode',choices=('random','uniform','learned'),default='learned')
    test.add_argument('--mask-seed',type=int,default=20261221)
    test.add_argument('--clues',type=int,default=3)
    test.add_argument('--k',type=int,nargs='+',default=[8,10,12])
    test.add_argument('--workers',type=int,default=4)
    test.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.action=='train':
        train(args.checkpoint,args.output,args.seed,args.steps)
    else:
        evaluate(args)


if __name__=='__main__':
    main()

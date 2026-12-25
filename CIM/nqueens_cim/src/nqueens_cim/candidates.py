"""Learn position scores on small boards. G17 stays frozen throughout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .inference import sha256_file
from .multisize_training import load_model
from .problem import enumerate_solutions
from .training import _atomic_json, _atomic_torch_save


SCHEMA = "nqueens-candidate-g17-v1"
SIZES = (6, 7, 8, 9)


def frozen_energy(path, n):
    model, config, step = load_model(path)
    if (config.group, config.seed, step) != ("G", 17, 150):
        raise ValueError("expected G17 validation checkpoint at step 150")
    energy = model.energy(n)
    w, b = energy.to_qubo().quadratic, energy.unary
    if np.any(w < 0) or not np.all((-b > 0) & (-b < w[w > 0].min())):
        raise ValueError("G17 pruning requires nonnegative edges stronger than placement rewards")
    return w, b


def allowed_mask(n, w, clues):
    fixed = np.asarray(clues, dtype=int)
    if (fixed.ndim != 1 or len(set(fixed)) != fixed.size or
            np.any((fixed < 0) | (fixed >= n*n)) or w[np.ix_(fixed, fixed)].any()):
        raise ValueError("invalid or conflicting clues")
    live = np.ones(n*n, dtype=bool)
    live[fixed] = False
    live &= ~w[:,fixed].any(1)
    return live.reshape(n,n)


def other_edges(n, w):
    """剔除已由匹配处理的行列关系。其余边直接来自冻结网络。"""
    r,c = np.divmod(np.arange(n*n),n)
    return torch.from_numpy(((w > 0) & (r[:,None]!=r) & (c[:,None]!=c)).astype(np.float32))


def features(live, edges):
    """每格的行列余量、G17 邻居密度和邻居的行列稀缺度。所有尺寸共享。"""
    mask = live.float()
    batch,n,_ = mask.shape
    row = mask.sum(2,keepdim=True).clamp_min(1)
    col = mask.sum(1,keepdim=True).clamp_min(1)
    def aggregate(values):
        return (values.reshape(batch,-1) @ edges).view(batch,n,n)
    def pair(a,b):
        return [torch.minimum(a,b),torch.maximum(a,b)]
    # 每行与每列的候选数分别归一化。稀缺位置的排斥对可选空间影响更大。
    nr,nc = aggregate(mask / row), aggregate(mask / col)
    degree = aggregate(mask)
    return torch.stack([
        *pair(row/n,col/n), *pair(1/row,1/col),
        degree/n, *pair(nr,nc),
        aggregate(mask * (1/row + 1/col).square())/4,
    ],dim=-1)


class CandidateNet(nn.Module):
    """每个位置使用同一 MLP，输入只依赖题面和候选图。"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,16),
                                 nn.SiLU(),nn.Linear(16,1))

    def forward(self,live,edges):
        return self.net(features(live,edges)).squeeze(-1).masked_fill(~live,-1e6)


def masked_batch(solutions,blocked,rng,batch):
    """只从训练终局抽取线索，其余皇后仅用作分类标签。"""
    n=solutions.shape[1]
    positions=solutions[rng.integers(len(solutions),size=batch)]
    clues=rng.integers(0,min(n//2,4)+1,size=(batch,1))
    fixed=rng.random((batch,n)).argsort(axis=1)<clues
    board=np.zeros((batch,n*n),bool)
    board[np.arange(batch)[:,None],positions]=True
    given=np.zeros_like(board)
    given[np.arange(batch)[:,None],positions]=fixed
    live=~(given | (given @ blocked))
    target=board & ~given
    if (target & ~live).any():
        raise ValueError("frozen model removed a training target")
    return tuple(torch.from_numpy(x.reshape(batch,n,n)) for x in (live,target))


def conditional_loss(logits,target):
    # 行、列各自归一化，只在未给出的皇后位置取对数概率。
    logp=(logits.log_softmax(1)+logits.log_softmax(2))/2
    return -(logp * target).sum()/target.sum()


def train(checkpoint:Path,output:Path,seed=17,steps=1000,batch=64):
    if steps < 1 or batch < 1:
        raise ValueError("steps and batch must be positive")
    output.mkdir(parents=True,exist_ok=True)
    if (output/'model.pt').exists():
        raise FileExistsError(output/'model.pt')
    torch.manual_seed(seed)
    model=CandidateNet()
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.003)
    data={}
    for n in SIZES:
        w,_=frozen_energy(checkpoint,n)
        positions=np.nonzero(enumerate_solutions(n))[1].reshape(-1,n)
        data[n]=(positions,w>0,other_edges(n,w),np.random.default_rng([seed,n]))
    history=[]
    for step in range(1,steps+1):
        optimizer.zero_grad(set_to_none=True)
        terms=[]
        for pos,blocked,edges,rng in data.values():
            live,target=masked_batch(pos,blocked,rng,batch)
            terms.append(conditional_loss(model(live,edges),target))
        loss=torch.stack(terms).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.0,error_if_nonfinite=True)
        optimizer.step()
        history.append(float(loss.detach()))
        if step%200==0 or step==steps:
            print(seed,step,round(float(np.mean(history[-100:])),5),flush=True)
    meta=dict(schema=SCHEMA,seed=seed,steps=steps,batch=batch,sizes=SIZES,
              g17_sha256=sha256_file(checkpoint),parameters=sum(x.numel() for x in model.parameters()))
    _atomic_torch_save(dict(**meta,state=model.state_dict()),output/'model.pt')
    _atomic_json(dict(**meta,training_nll=history),output/'training.json')


def load_candidate(path,checkpoint):
    data=torch.load(path,weights_only=True,map_location='cpu')
    if data['schema']!=SCHEMA or data['g17_sha256']!=sha256_file(checkpoint):
        raise ValueError("candidate and frozen model mismatch")
    model=CandidateNet()
    model.load_state_dict(data['state'])
    return model.eval()


def random_matching(live,rng):
    """复现先前的随机增广路匹配。每轮至多给每行每列添一个候选。"""
    order=[rng.permutation(np.flatnonzero(a)).tolist() for a in live]
    by_col={}
    def place(i,visited):
        for j in order[i]:
            if j in visited:continue
            visited.add(j)
            if j not in by_col or place(by_col[j],visited):
                by_col[j]=i
                return True
        return False
    for i in rng.permutation(np.flatnonzero(live.any(1))):
        place(int(i),set())
    return np.asarray(list(by_col.values()),int),np.asarray(list(by_col),int)


def weighted_matching(live,score):
    """先最大化匹配数，再最大化得分和。禁止边仅用于补齐方阵，输出时移除。"""
    from scipy.optimize import linear_sum_assignment
    n=len(live)
    scale=max(1.,float(np.abs(score[live]).max(initial=0.)))
    cost=np.where(live,-score/scale,2*n+1)
    r,c=linear_sum_assignment(cost)
    ok=live[r,c]
    return r[ok],c[ok]


@torch.no_grad()
def candidate_sets(live,edges,model,mode,seed,budgets):
    if not budgets or min(budgets)<1 or max(budgets)>len(live):
        raise ValueError("expected budgets 1..N")
    left=live.copy()
    keep=np.zeros_like(left)
    rng=np.random.default_rng(seed)
    if mode=='learned':
        score=model(torch.from_numpy(live[None]),edges)[0].numpy()
    elif mode not in ('random','uniform'):
        raise ValueError(f"unknown scoring mode {mode}")
    result={}
    for k in range(1,max(budgets)+1):
        if mode=='random':
            row,col=random_matching(left,rng)
        else:
            jitter=rng.random(left.shape)*1e-5
            row,col=weighted_matching(left,score+jitter if mode=='learned' else jitter)
        keep[row,col]=True
        left[row,col]=False
        if k in budgets:
            result[k]=np.flatnonzero(keep)
    return result


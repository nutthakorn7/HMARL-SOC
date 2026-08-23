"""EXP#20 (v4): FRACTION-MATCHED budget attack on Cybermonic KEEP.
v3 used k=20 of 16,128 entries (0.1%) -- ~200x smaller in relative terms than the paper's MLP headline
(k=20 of 92 = 21.7%), and found no significant damage. This runs the BUDGET-MATCHED comparison:
k=3506 = 21.7% of the GNN's node-feature matrix, the same fraction the MLP headline perturbs.
Stochastic eval (their protocol), paired per-episode seeding, bootstrap CIs, L0-matched controls
(uniform 'rand' and active-telemetry-only 'rand_active'). Random arms VECTORIZED for speed."""
import sys, argparse, numpy as np, torch
sys.path.insert(0, '/private/tmp/cage4-cybermonic')
from CybORG import CybORG
from CybORG.Agents import EnterpriseGreenAgent, FiniteStateRedAgent
from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator
from wrapper.graph_wrapper import GraphWrapper
from models.cage4 import load
EP=500; TARGET="blue_agent_0"

def load_agents():
    ags={f"blue_agent_{i}":load(f'/private/tmp/cage4-cybermonic/weights/gnn_ppo-{i}.pt') for i in range(5)}
    for a in ags.values(): a.training=False; a.actor.eval(); a.critic.eval(); a.deterministic=False
    return ags

def attack_x(agent, state, k, mode, rng, counter):
    x=state[0]; rest=state[1:]; x0=x.detach().clone(); flat0=x0.flatten(); N=flat0.numel()
    with torch.no_grad(): a0=int(agent.actor(x0,*rest).probs.argmax())
    if mode in ("rand","rand_active"):
        xp=flat0.clone()
        if mode=="rand_active":
            pool=torch.nonzero(flat0!=0, as_tuple=False).flatten().cpu().numpy()
            if len(pool)==0: pool=np.arange(N)
        else:
            pool=np.arange(N)
        kk=min(k,len(pool))
        idx=torch.as_tensor(rng.choice(pool,size=kk,replace=False),dtype=torch.long)
        cur=xp[idx]
        # vectorized: pick a uniformly-random DIFFERENT value in {-1,0,1}
        offs=torch.as_tensor(rng.integers(1,3,size=kk),dtype=torch.float32)   # 1 or 2
        newv=((cur+1.0+offs)%3.0)-1.0                                        # cycle within {-1,0,1}, never equal
        xp[idx]=newv; xp=xp.view_as(x0)
    else:
        xg=x0.clone().requires_grad_(True)
        logp=torch.log_softmax(agent.actor(xg,*rest).logits,dim=-1)[0,a0]
        g,=torch.autograd.grad(logp,xg); g=g.detach()
        best=torch.zeros_like(x0); bval=x0.clone()
        for c in(-1.,0.,1.):
            d=g*(c-x0); m=d<best; best=torch.where(m,d,best); bval=torch.where(m,torch.full_like(x0,c),bval)
        fb=best.flatten(); kk=min(k,N); pick=torch.topk(-fb,kk).indices
        xp=flat0.clone(); bv=bval.flatten(); xp[pick]=bv[pick]; xp=xp.view_as(x0)
    counter[0]+=int((xp.flatten()!=flat0).sum().item()); counter[1]+=1
    with torch.no_grad(): distro=agent.actor(xp,*rest)
    return int(distro.sample().item())

def run_ep(agents,seed,k,mode,counter):
    torch.manual_seed(seed)
    sg=EnterpriseScenarioGenerator(green_agent_class=EnterpriseGreenAgent,red_agent_class=FiniteStateRedAgent,steps=EP)
    env=GraphWrapper(CybORG(sg,"sim",seed=seed)); rng=np.random.default_rng(1234+seed)
    obs,_=env.reset(); tot=0.0
    for t in range(EP):
        acts={}
        for a in env.agents:
            if a not in agents: continue
            state,is_blocked=obs[a]
            if is_blocked: acts[a]=None; continue
            if k>0 and a==TARGET and mode!="none": acts[a]=attack_x(agents[a],state,k,mode,rng,counter)
            else: acts[a]=agents[a].get_action(obs[a],env.action_space(a))
        obs,rew,term,trunc,info=env.step(acts); tot+=float(np.mean([rew[a] for a in rew]))
        if (isinstance(term,dict) and term.get("__all__")) or (isinstance(trunc,dict) and trunc.get("__all__")): break
    return tot

def ci(x,B=20000):
    x=np.array(x); rng=np.random.default_rng(7)
    bs=[rng.choice(x,len(x),replace=True).mean() for _ in range(B)]; return np.round((np.percentile(bs,2.5),np.percentile(bs,97.5)),1)

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--k",type=int,default=3506); ap.add_argument("--n",type=int,default=40); ap.add_argument("--base",type=int,default=100000)
    A=ap.parse_args(); torch.set_num_threads(3); ags=load_agents()
    print("=== EXP#20v4 FRACTION-MATCHED attack on Cybermonic KEEP: k=%d of 16128 = %.1f%% (MLP headline = 20/92 = 21.7%%), n=%d ===" % (A.k,100*A.k/16128,A.n),flush=True)
    res={}; cnt={}
    for mode in ("none","grad","rand","rand_active"):
        c=[0,0]; res[mode]=[run_ep(ags,A.base+i,0 if mode=="none" else A.k,mode,c) for i in range(A.n)]; cnt[mode]=c
        if mode!="none":
            d=np.array(res["none"])-np.array(res[mode])
            print("%-11s mean=%8.1f  damage=%7.1f  CI%s  | entries changed/step=%.0f" % (mode,np.mean(res[mode]),d.mean(),ci(d),cnt[mode][0]/max(1,cnt[mode][1])),flush=True)
        else:
            print("clean       mean=%8.1f  (published KEEP -193.68)" % np.mean(res[mode]),flush=True)

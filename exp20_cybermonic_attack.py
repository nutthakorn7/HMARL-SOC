"""EXP#20 (v3, FINAL): attack Cybermonic KEEP, STOCHASTIC eval, paired seeding, bootstrap CIs.
Adds two attribution controls per advisor: (rand) uniform L0-matched flip; (rand_active) L0-matched
flip restricted to currently-ACTIVE (non-zero) node-feature entries -- i.e. random suppression of real
telemetry -- to prove 'random ~ 0' is about GUIDANCE, not about random landing on inert entries.
Also logs mean #entries actually changed per arm (all arms change exactly k by construction)."""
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
    x=state[0]; rest=state[1:]; x0=x.detach().clone(); flat0=x0.flatten()
    with torch.no_grad(): a0=int(agent.actor(x0,*rest).probs.argmax())
    if mode in ("rand","rand_active"):
        xp=flat0.clone()
        if mode=="rand_active":
            pool=torch.nonzero(flat0!=0, as_tuple=False).flatten().cpu().numpy()   # active telemetry only
            if len(pool)==0: pool=np.arange(flat0.numel())
        else:
            pool=np.arange(flat0.numel())
        idx=rng.choice(pool,size=min(k,len(pool)),replace=False)
        for j in idx:
            cur=xp[j].item(); cands=[v for v in(-1.,0.,1.) if v!=cur]; xp[j]=cands[rng.integers(len(cands))]
        xp=xp.view_as(x0)
    else:
        xg=x0.clone().requires_grad_(True)
        logp=torch.log_softmax(agent.actor(xg,*rest).logits,dim=-1)[0,a0]
        g,=torch.autograd.grad(logp,xg); g=g.detach()
        best=torch.zeros_like(x0); bval=x0.clone()
        for c in(-1.,0.,1.):
            d=g*(c-x0); m=d<best; best=torch.where(m,d,best); bval=torch.where(m,torch.full_like(x0,c),bval)
        fb=best.flatten(); k=min(k,fb.numel()); pick=torch.topk(-fb,k).indices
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
    ap=argparse.ArgumentParser(); ap.add_argument("--k",type=int,default=20); ap.add_argument("--n",type=int,default=40); ap.add_argument("--base",type=int,default=100000)
    A=ap.parse_args(); torch.set_num_threads(3); ags=load_agents()
    print("=== EXP#20v3 STOCHASTIC attack on Cybermonic KEEP, k=%d (of 84x192=16128, ~0.1%%) n=%d ===" % (A.k,A.n),flush=True)
    res={}; cnt={}
    for mode in ("none","grad","rand","rand_active"):
        c=[0,0]; res[mode]=[run_ep(ags,A.base+i,0 if mode=="none" else A.k,mode,c) for i in range(A.n)]; cnt[mode]=c
    clean=np.array(res["none"])
    print("clean mean=%.1f  per-ep range [%d,%d]  (published KEEP -193.68)" % (clean.mean(),min(clean),max(clean)),flush=True)
    for mode in ("grad","rand","rand_active"):
        d=clean-np.array(res[mode]); nch=cnt[mode][0]/max(1,cnt[mode][1])
        print("%-11s mean=%.1f  damage=%.1f  CI%s  | mean #entries changed/step=%.1f" % (mode,np.mean(res[mode]),d.mean(),ci(d),nch),flush=True)

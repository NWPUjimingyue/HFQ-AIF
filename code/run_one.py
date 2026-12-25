import numpy as np, time
from gridsim import Grid
from controllers import *
def run(ctrl_name, lam_fn, T, seed=0, noise=1.0, incident=None, record=10, ctrl_kw=None, policy=None, Gkw=None, rec_links=False):
    g = Grid(seed=seed, **(Gkw or {})); B = Beliefs(g, noise)
    kw = ctrl_kw or {}
    ctrl = {'FT': FixedTime, 'MP': MaxPressure, 'MPC': MPC, 'AIF': AIF}[ctrl_name](g, B, **kw) if ctrl_name != 'MARL' else policy(g, B)
    rec = []; last_exit = 0; LN = []
    for t in range(T):
        if t % DT == 0:
            o, _ = g.observe(noise); B.update(o); ctrl.decide(t)
        blocked = ()
        if incident is not None and incident[1] <= t < incident[2]: blocked = (incident[0],)
        g.step(lam_fn(t), blocked)
        if (t+1) % record == 0:
            rec.append((t+1, lam_fn(t), g.n[g.internal].sum()/(len(g.internal)*g.Q), (g.cum_exit-last_exit)*3600/record,
                        g.buf.sum(), g.gridlocked_cycles(), g.max_cluster(), sum(b is not None for b in g.box)))
            last_exit = g.cum_exit
            if rec_links: LN.append(g.n.copy())
    rec = np.array(rec)
    if rec_links: g.link_rec = np.array(LN)
    return rec, g
if __name__ == '__main__':
    for c in ['FT','MP','MPC','AIF']:
        for lam in [0.12,0.16,0.20]:
            t0=time.time(); rec,g=run(c, lambda t: lam, 3600, seed=1)
            r=rec[len(rec)//2:]
            print(f"{c} lam={lam} dens={r[:,2].mean():.3f} flow={r[:,3].mean():.0f} buf={r[-1,4]:.0f} grid={r[:,5].mean():.2f} clus={r[:,6].mean():.1f} box={r[:,7].mean():.2f} time={time.time()-t0:.1f}s")

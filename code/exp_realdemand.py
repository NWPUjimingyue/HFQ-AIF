"""Controller benchmark under recorded real demand (Hangzhou 4x4, Jinan 3x4), controller settings transferred
from the synthetic validation tuning without retuning. Usage: python exp_realdemand.py probe|ramp DATASET"""
import numpy as np, sys, pickle, time, os
from realgrid import RealGrid
from controllers import FixedTime, MaxPressure, MPC, AIF, Beliefs, DT
SEL = pickle.load(open('out/selected.pkl', 'rb'))

def make_ctrl(name, g, B):
    if name == 'MARL':
        import __main__, marl
        __main__.MLP = marl.MLP; marl.PRESS = True
        return marl.make_policy(pickle.load(open('out/marl_net_v3.pkl', 'rb')))(g, B)
    cls = {'FT': FixedTime, 'MP': MaxPressure, 'MPC': MPC, 'AIF': AIF}[name]
    return cls(g, B, **SEL[name])

def run(name, ds, kap_fn, T, seed, noise=1.0, record=60):
    g = RealGrid(ds, seed=seed); B = Beliefs(g, noise); ctrl = make_ctrl(name, g, B); rec = []; ex0 = 0
    for t in range(T):
        if t % DT == 0:
            o, _ = g.observe(noise); B.update(o); ctrl.decide(t)
        g.step(kap_fn(t))
        if (t + 1) % record == 0:
            rec.append((t + 1, kap_fn(t), g.n[g.internal].sum()/(len(g.internal)*g.Q), (g.cum_exit - ex0)*3600/record,
                        g.buf.sum(), g.gridlocked_cycles(), g.max_cluster(), g.rejected, g.cum_demand, g.cum_exit))
            ex0 = g.cum_exit
    return np.array(rec), dict(delay=g.veh_sec/max(g.cum_exit, 1), exit=g.cum_exit, demand=g.cum_demand, rejected=g.rejected)

def probe(ds):
    for name in ['FT', 'MP']:
        for kap in [1.0, 2.0, 3.0, 4.0, 6.0]:
            rec, m = run(name, ds, lambda t: kap, 5400, seed=1)
            print(ds, name, kap, 'dens', np.round(rec[::15, 2], 3), 'flow', int(rec[-10:, 3].mean()), 'grid', rec[-10:, 5].mean(), 'rej', m['rejected'], 'dem', m['demand'], flush=True)

def ramp(ds, ctrls=('FT', 'MP', 'MPC', 'MARL', 'AIF'), seeds=range(6), kmax=None, Th=4*3600):
    """triangular loading-unloading ramp of the real demand: kappa from k0 to kmax and back over 2 Th"""
    k0 = 0.5; kmax = kmax or {'Hangzhou': 6.0, 'Jinan': 2.6, 'Jinan2500': 3.0, 'Jinan2000': 3.8}[ds]
    kap = lambda t: k0 + (kmax - k0)*(t/Th if t < Th else max(0.0, (2*Th - t)/Th))
    res = {}
    for name in ctrls:
        for s in seeds:
            t0 = time.time(); rec, m = run(name, ds, kap, 2*Th, seed=200 + s); res[(name, s)] = (rec, m)
            print(ds, name, s, 'delay %.0f' % m['delay'], 'exit', m['exit'], 'rej', m['rejected'], 'peak grid', rec[:, 5].max(), 'time %.0f' % (time.time() - t0), flush=True)
            pickle.dump(res, open(f'out/realdemand_{ds}.pkl', 'wb'))

if __name__ == '__main__':
    {'probe': probe, 'ramp': ramp}[sys.argv[1]](sys.argv[2])

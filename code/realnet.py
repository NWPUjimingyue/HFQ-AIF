"""Real road networks from the Transportation Networks for Research repository (TNTP format):
parsing, user-equilibrium assignment (Frank-Wolfe with BPR costs) and construction of the HFQ
structure (movements, downstream adjacency, conflict-area and gridlock-cycle hyperedges)."""
import numpy as np, re, os
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

TNTP = os.environ.get('TNTP', 'data/TransportationNetworks')
NETS = {'Friedrichshain': 'Berlin-Friedrichshain/friedrichshain-center',
        'Prenzlauerberg': 'Berlin-Prenzlauerberg-Center/berlin-prenzlauerberg-center',
        'Tiergarten': 'Berlin-Tiergarten/berlin-tiergarten',
        'Mitte': 'Berlin-Mitte-Center/berlin-mitte-center',
        'SiouxFalls': 'SiouxFalls/SiouxFalls'}

def _meta(txt, key):
    m = re.search(r'<%s>\s*([0-9.]+)' % key, txt); return float(m.group(1)) if m else None

def read_net(name):
    base = os.path.join(TNTP, NETS[name]); txt = open(base + '_net.tntp').read()
    nz, nn, ft = int(_meta(txt, 'NUMBER OF ZONES')), int(_meta(txt, 'NUMBER OF NODES')), int(_meta(txt, 'FIRST THRU NODE'))
    body = txt.split('<END OF METADATA>')[1]
    rows = []
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith('~'): continue
        v = line.replace(';', '').split()
        rows.append([float(a) for a in v[:10]])
    R = np.array(rows)
    net = dict(name=name, nz=nz, nn=nn, ft=ft, a=R[:, 0].astype(int)-1, b=R[:, 1].astype(int)-1, cap=R[:, 2], length=R[:, 3],
               t0=R[:, 4], B=R[:, 5], pw=R[:, 6])
    # trips
    ttxt = open(base + '_trips.tntp').read().split('<END OF METADATA>')[1]
    OD = np.zeros((nz, nz)); o = None
    for line in ttxt.splitlines():
        line = line.strip()
        if line.startswith('Origin'): o = int(line.split()[1]) - 1; continue
        for m in re.finditer(r'(\d+)\s*:\s*([0-9.eE+-]+)', line): OD[o, int(m.group(1)) - 1] += float(m.group(2))
    net['OD'] = OD
    nf = base + '_node.tntp'
    if os.path.exists(nf):
        xy = np.full((nn, 2), np.nan)
        for line in open(nf).read().splitlines()[1:]:
            v = line.replace(';', '').split()
            if len(v) >= 3:
                try: xy[int(v[0]) - 1] = float(v[1]), float(v[2])
                except ValueError: pass
        net['xy'] = xy
    # zone nodes (indices < nz) are centroids; links touching them are connectors
    net['conn'] = (net['a'] < nz) | (net['b'] < nz) if ft > 1 else np.zeros(len(net['a']), bool)
    return net

def bpr(net, v):
    return net['t0']*(1 + net['B']*(v/np.maximum(net['cap'], 1e-9))**net['pw'])

def _aon(net, cost):
    """all-or-nothing loading of the OD matrix on shortest paths; centroids are not used as through nodes"""
    nn, nz, a, b = net['nn'], net['nz'], net['a'], net['b']; L = len(a)
    c = np.maximum(cost, 1e-6)
    # block through-movement at centroids (ft > 1): split each centroid into origin (out-links) and destination (in-links)
    if net['ft'] > 1:
        bb = np.where(b < nz, b + nn, b)        # destinations of connectors -> sink copies
        G = sp.csr_matrix((c, (a, bb)), shape=(nn + nz, nn + nz))
    else:
        bb = b; G = sp.csr_matrix((c, (a, b)), shape=(nn, nn))
    eid = {}
    for k in range(L): eid[(a[k], bb[k])] = k
    flow = np.zeros(L)
    for o in range(nz):
        dem = net['OD'][o]
        if dem.sum() <= 0: continue
        dist, pred = dijkstra(G, indices=o, return_predecessors=True)
        for d in np.where(dem > 0)[0]:
            if d == o: continue
            t = d + nn if net['ft'] > 1 else d
            if not np.isfinite(dist[t]): continue
            while t != o:
                p = pred[t]; flow[eid[(p, t)]] += dem[d]; t = p
    return flow

def frank_wolfe(net, iters=300, tol=1e-5, verbose=False):
    v = _aon(net, net['t0'])
    for it in range(iters):
        t = bpr(net, v); y = _aon(net, t); d = y - v
        gap = -(t*d).sum()/max((t*v).sum(), 1e-12)
        if gap < tol: break
        lo, hi = 0.0, 1.0
        for _ in range(40):                       # bisection line search on the Beckmann objective
            m = 0.5*(lo + hi)
            if (bpr(net, v + m*d)*d).sum() > 0: hi = m
            else: lo = m
        v = v + 0.5*(lo + hi)*d
        if verbose and it % 20 == 0: print(it, gap)
    return v, gap

def directed_cycles(adj, nmax=4, allowed=None):
    """simple directed node cycles of length 3..nmax (each listed once, starting at its smallest node)"""
    cyc = []
    for s in range(len(adj)):
        if allowed is not None and not allowed[s]: continue
        stack = [(s, [s])]
        while stack:
            u, path = stack.pop()
            for w in adj[u]:
                if allowed is not None and not allowed[w]: continue
                if w == s and len(path) >= 3: cyc.append(list(path)); continue
                if w <= s or w in path or len(path) >= nmax: continue
                stack.append((w, path + [w]))
    return cyc

def hfq_structure(net, flow, rfloor=0.02, cycles=True):
    """movements = physical (non-connector) links. Returns dict with demand pattern r (v/c), adjacency lists,
    hyperedges (conflict areas: incoming movements of a node with >= 3 members; block cycles of 3-4 links)."""
    phys = np.where(~net['conn'] & (net['cap'] < 9e5))[0]
    idx = -np.ones(len(net['a']), int); idx[phys] = np.arange(len(phys))
    a, b = net['a'][phys], net['b'][phys]; N = len(phys)
    r = np.maximum(flow[phys]/net['cap'][phys], rfloor)
    # downstream adjacency (no U-turns): j receives discharge of i
    out_of = {}
    for i in range(N): out_of.setdefault(a[i], []).append(i)
    down = [[j for j in out_of.get(b[i], []) if b[j] != a[i]] for i in range(N)]
    # conflict areas
    inc = {}
    for i in range(N): inc.setdefault(b[i], []).append(i)
    H_conf = [sorted(v) for v in inc.values() if len(v) >= 3]
    # gridlock cycles over physical nodes
    H_cyc = []
    if cycles:
        nodes = np.unique(np.r_[a, b]); nmap = {u: k for k, u in enumerate(nodes)}
        adjn = [[] for _ in nodes]; lid = {}
        for i in range(N):
            adjn[nmap[a[i]]].append(nmap[b[i]]); lid[(nmap[a[i]], nmap[b[i]])] = i
        for c in directed_cycles(adjn, 4):
            H_cyc.append([lid[(c[q], c[(q+1) % len(c)])] for q in range(len(c))])
    return dict(N=N, phys=phys, a=a, b=b, r=r, down=down, H=H_conf + H_cyc, nconf=len(H_conf), ncyc=len(H_cyc),
                cap=net['cap'][phys], length=net['length'][phys])

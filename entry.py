"""Beat-the-slime entry: candidate mesh over peaks + dense spots, constraint-aware
pruning, then simulated-annealing edge add/remove/swap against internal
coverage/detour/cut-off targets. Deterministic seed, fixed step count."""
import json,sys
import numpy as np, networkx as nx
from scipy.spatial import cKDTree, Delaunay
from collections import Counter,defaultdict
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

def build(city,cov_t=None,det_t=1.38,cut_t=0.025,N=170,spacing=1.35,verbose=False):
    people=np.array(city['people'],float); peaks=np.array(city['peaks'],float); tot=people[:,2].sum()
    if cov_t is None:
        conc=people[people[:,2]>=2000,2].sum()/tot
        cov_t=float(np.clip(conc+0.05,0.56,0.78))
        if tot<3.5e6: det_t,cut_t=1.45,0.07
    tree=cKDTree(people[:,:2]); lists=tree.query_ball_point(people[:,:2],1.5)
    sm=np.array([people[l,2].sum() for l in lists])
    nodes=list(peaks); peak_idx=list(range(len(peaks))); covered=np.zeros(len(people),bool)
    for l in tree.query_ball_point(peaks,2.0): covered[l]=True
    cand=np.argsort(-sm)[:3000]
    while len(nodes)<N:
        best=None; nd=np.array(nodes); ndt=cKDTree(nd)
        for i in cand:
            if covered[i]: continue
            if ndt.query(people[i,:2])[0]<=spacing: continue
            gain=people[lists[i]][~covered[lists[i]],2].sum()
            if best is None or gain>best[0]: best=(gain,i)
        if best is None or best[0]<=0: break
        nodes.append(people[best[1],:2]); covered[lists[best[1]]]=True
    nodes=np.array(nodes,float); edges=set()
    for t in Delaunay(nodes).simplices:
        for a,b in [(t[0],t[1]),(t[1],t[2]),(t[2],t[0])]: edges.add(tuple(sorted((int(a),int(b)))))
    dd,ii=cKDTree(nodes).query(nodes,k=10)
    for a in range(len(nodes)):
        for b in ii[a,1:]: edges.add(tuple(sorted((a,int(b)))))
    E=np.array(sorted(edges)); L=np.hypot(*(nodes[E[:,0]]-nodes[E[:,1]]).T)
    keep=L<11; E,L=E[keep],L[keep]
    while True:
        G=nx.Graph();G.add_nodes_from(range(len(nodes)));G.add_edges_from([tuple(e) for e in E])
        comps=[list(c) for c in nx.connected_components(G)]
        if len(comps)<=1: break
        comps.sort(key=len,reverse=True);main=comps[0];mt=cKDTree(nodes[main]);add=[]
        for comp in comps[1:]:
            dd,ii=mt.query(nodes[comp]);k=int(np.argmin(dd));add.append([comp[k],main[ii[k]]])
        E=np.vstack([E,np.array(add)]);L=np.hypot(*(nodes[E[:,0]]-nodes[E[:,1]]).T)
    cell_lists=[]
    for ei,(a,b) in enumerate(E):
        p,q=nodes[a],nodes[b]; m=max(2,int(L[ei]/0.25)+1)
        pts=p+(q-p)*np.linspace(0,1,m)[:,None]; sset=set()
        for l in tree.query_ball_point(pts,1.0): sset.update(l)
        idx=np.array(sorted(sset)) if sset else np.array([],int)
        if len(idx):
            X=people[idx,:2];v=q-p;t=np.clip(((X-p)@v)/(v@v),0,1);d=np.hypot(*(X-(p+t[:,None]*v)).T);idx=idx[d<=1.0]
        cell_lists.append(idx)
    count=np.zeros(len(people),int)
    for idx in cell_lists: count[idx]+=1
    alive=np.ones(len(E),bool); protected=np.zeros(len(E),bool)
    cov=lambda: people[count>0,2].sum()/tot
    straight=np.array([[np.hypot(*(peaks[i]-peaks[j])) for j in range(len(peaks))] for i in range(len(peaks))])
    def metrics():
        ei=np.where(alive)[0]
        G=nx.Graph();G.add_nodes_from(range(len(nodes)))
        for e in ei: G.add_edge(int(E[e,0]),int(E[e,1]),km=float(L[e]))
        comp=nx.node_connected_component(G,0)
        if any(p not in comp for p in peak_idx): return None
        # dijkstra scipy
        rows=np.r_[E[ei,0],E[ei,1]];cols=np.r_[E[ei,1],E[ei,0]];w=np.r_[L[ei],L[ei]]
        D=dijkstra(csr_matrix((w,(rows,cols)),shape=(len(nodes),len(nodes))),indices=peak_idx)
        det=np.mean([D[i,peak_idx[j]]/straight[i,j] for i in range(len(peaks)) for j in range(i+1,len(peaks))])
        length=sum(G[u][v]['km'] for u,v in G.subgraph(comp).edges)
        bridges=list(nx.bridges(G.subgraph(comp)))
        H=nx.Graph();H.add_nodes_from(comp);H.add_edges_from(G.subgraph(comp).edges);H.remove_edges_from(bridges)
        part={u:i for i,c in enumerate(nx.connected_components(H)) for u in c}
        held=Counter(part[p] for p in peak_idx); T=nx.Graph()
        for u,v in bridges: T.add_edge(part[u],part[v],km=G[u][v]['km'])
        cutkm=0
        for c in nx.connected_components(T):
            root=next(iter(c)); total=sum(held[i] for i in c); par=dict((ch,pa) for pa,ch in nx.dfs_edges(T,root)); below={}
            for u in nx.dfs_postorder_nodes(T,root):
                below[u]=below.get(u,0)+held.get(u,0)
                if u in par:
                    below[par[u]]=below.get(par[u],0)+below[u]
                    if 0<below[u]<total: cutkm+=T[u][par[u]]['km']
        sep=set()
        for c in nx.connected_components(T):
            root=next(iter(c)); total=sum(held[i] for i in c); par=dict((ch,pa) for pa,ch in nx.dfs_edges(T,root)); below={}
            for u in nx.dfs_postorder_nodes(T,root):
                below[u]=below.get(u,0)+held.get(u,0)
                if u in par:
                    below[par[u]]=below.get(par[u],0)+below[u]
                    if 0<below[u]<total:
                        # find bridge connecting parts u-par[u]
                        for x,y in bridges:
                            if {part[x],part[y]}=={u,par[u]}: sep.add(tuple(sorted((x,y))))
        return length,float(det),cutkm/length,D,sep
    batch=6
    while batch>=1:
        m=metrics()
        if m is None: break
        length,det,cut,D,bridges=m
        uniq=np.zeros(len(E))
        for ei,idx in enumerate(cell_lists):
            if alive[ei] and len(idx): uniq[ei]=people[idx[count[idx]==1],2].sum()
        # betweenness approx: tightness count
        bet=np.zeros(len(E))
        Dp=D[:,peak_idx]
        for ei in np.where(alive)[0]:
            a,b=int(E[ei,0]),int(E[ei,1])
            via=np.minimum(D[:,a][:,None]+L[ei]+D[:,b][None,:],D[:,b][:,None]+L[ei]+D[:,a][None,:])
            # pairs where edge is on a shortest path (via approx equals Dp) weighted by slack sensitivity
            bet[ei]=np.triu((via<=Dp+0.01),1).sum()
        # weights: penalty per unit constraint consumption
        wcov=1.0/max(cov()-cov_t,0.01)
        wdet=0.5/max(det_t-det,0.01)
        cand=[]
        for ei in np.where(alive & ~protected)[0]:
            a,b=int(E[ei,0]),int(E[ei,1])
            if tuple(sorted((a,b))) in bridges: continue
            cost=wcov*(uniq[ei]/tot)+wdet*(bet[ei]/1225)*0.02+(2.0/max(cut_t-cut,0.01))*(bet[ei]/1225)*(L[ei]/length)
            cand.append((cost/L[ei],ei))
        if not cand: break
        cand.sort(); trial=[ei for _,ei in cand[:batch]]
        for ei in trial: alive[ei]=False;count[cell_lists[ei]]-=1
        m2=metrics()
        ok=m2 is not None and cov()>=cov_t and m2[1]<=det_t and m2[2]<=cut_t
        if not ok:
            for ei in trial: alive[ei]=True;count[cell_lists[ei]]+=1
            if batch==1:
                protected[trial[0]]=True
                if protected.sum()>400: break
            batch=max(1,batch//2)
    # drop non-peak-component edges
    G=nx.Graph();G.add_nodes_from(range(len(nodes)))
    for ei in np.where(alive)[0]: G.add_edge(int(E[ei,0]),int(E[ei,1]))
    comp=nx.node_connected_component(G,0)
    links=[[int(E[ei,0]),int(E[ei,1])] for ei in np.where(alive)[0] if E[ei,0] in comp]
    net={"nodes":nodes.tolist(),"links":links,"peaks":peak_idx}
    net["_state"]=(nodes,E,L,cell_lists,alive,count,peak_idx,people,tot,cov_t,det_t,cut_t)
    return net

def improve(net,iters=160000,seed=1,T0=6.0):
    nodes,E,L,cell_lists,alive,count,peak_idx,people,tot,cov_t,det_t,cut_t=net.pop("_state")
    alive=alive.copy();count=count.copy();peaks=nodes[peak_idx];n=len(nodes)
    straight=np.array([[np.hypot(*(peaks[i]-peaks[j])) for j in range(len(peaks))] for i in range(len(peaks))])
    iu=np.triu_indices(len(peaks),1); inv=1.0/straight[iu]
    pop=people[:,2]
    cov_pop=float(pop[count>0].sum()); length=float(L[alive].sum())
    adj=[[] for _ in range(n)]
    def metrics():
        ei=np.where(alive)[0]
        rows=np.r_[E[ei,0],E[ei,1]];cols=np.r_[E[ei,1],E[ei,0]];w=np.r_[L[ei],L[ei]]
        D=dijkstra(csr_matrix((w,(rows,cols)),shape=(n,n)),indices=peak_idx)
        Dp=D[:,peak_idx]
        if not np.isfinite(Dp).all(): return None
        det=float((Dp[iu]*inv).mean())
        # bridges via DFS lowlink
        adj=[[] for _ in range(n)]
        for e in ei:
            a,b=int(E[e,0]),int(E[e,1]);adj[a].append((b,e));adj[b].append((a,e))
        disc=[-1]*n;low=[0]*n;timer=[0];bridges=[]
        def dfs(u,pe):
            disc[u]=low[u]=timer[0];timer[0]+=1
            for v,e in adj[u]:
                if e==pe: continue
                if disc[v]==-1:
                    dfs(v,e);low[u]=min(low[u],low[v])
                    if low[v]>disc[u]: bridges.append(e)
                else: low[u]=min(low[u],disc[v])
        dfs(0,-1)
        disc_len=float(sum(L[e] for e in ei if disc[int(E[e,0])]==-1))
        # components without bridges
        part=[-1]*n;comp=0;bset=set(bridges)
        for s in range(n):
            if disc[s]==-1 or part[s]!=-1: continue
            stack=[s];part[s]=comp
            while stack:
                u=stack.pop()
                for v,e in adj[u]:
                    if e in bset or part[v]!=-1: continue
                    part[v]=comp;stack.append(v)
            comp+=1
        held=Counter(part[p] for p in peak_idx)
        # bridge tree cutoff
        tadj=defaultdict(list)
        for e in bridges:
            a,b=part[int(E[e,0])],part[int(E[e,1])];tadj[a].append((b,e));tadj[b].append((a,e))
        total_peaks=len(peak_idx);cutkm=0.0;seen=set()
        for s in list(tadj):
            if s in seen: continue
            order=[];stack=[(s,-1)];seen.add(s);par={}
            while stack:
                u,pe=stack.pop();order.append(u)
                for v,e in tadj[u]:
                    if e==pe or v in seen: continue
                    seen.add(v);par[v]=(u,e);stack.append((v,e))
            below={u:held.get(u,0) for u in order}
            for u in reversed(order):
                if u in par:
                    pu,e=par[u];below[pu]+=below[u]
                    if 0<below[u]<total_peaks: cutkm+=L[e]
        return length,det,cutkm/length,cov_pop/tot,disc_len
    def obj(m):
        if m is None:return 1e9
        length_,det,cut,cov,disc=m
        return length_+30000*max(0,cov_t-cov)+12000*max(0,det-det_t)+50000*max(0,cut-cut_t)+20*disc
    cur=metrics();cur_o=obj(cur);best_o=cur_o;best_alive=alive.copy();best_m=cur
    pass
    rng=np.random.default_rng(seed)
    for it in range(iters):
        alive_idx=np.where(alive)[0];dead_idx=np.where(~alive)[0]
        r=rng.random()
        if r<0.45: moves=[(int(rng.choice(alive_idx)),False)]
        elif r<0.62: moves=[(int(rng.choice(dead_idx)),True)]
        elif r<0.9: moves=[(int(rng.choice(dead_idx)),True),(int(rng.choice(alive_idx)),False)]
        else: moves=[(int(rng.choice(dead_idx)),True),(int(rng.choice(alive_idx)),False),(int(rng.choice(alive_idx)),False)]
        changed=[]
        for ei,val in moves:
            if alive[ei]!=val:
                alive[ei]=val;changed.append((ei,val))
                idx=cell_lists[ei]
                if val:
                    length+=L[ei];cov_pop+=float(pop[idx[count[idx]==0]].sum());count[idx]+=1
                else:
                    length-=L[ei];count[idx]-=1;cov_pop-=float(pop[idx[count[idx]==0]].sum())
        m=metrics();o=obj(m)
        cyc=40000;T=(T0*(0.55**(it//cyc)))*(1-(it%cyc)/cyc)+0.3
        if o<cur_o or rng.random()<np.exp(-(o-cur_o)/T):
            cur,cur_o=m,o
        else:
            for ei,val in reversed(changed):
                idx=cell_lists[ei]
                if val:
                    length-=L[ei];count[idx]-=1;cov_pop-=float(pop[idx[count[idx]==0]].sum())
                else:
                    length+=L[ei];cov_pop+=float(pop[idx[count[idx]==0]].sum());count[idx]+=1
                alive[ei]=not val
        if cur_o<best_o: best_o=cur_o;best_alive=alive.copy();best_m=cur
        pass
    alive[:]=best_alive
    pass
    G=nx.Graph();G.add_nodes_from(range(n))
    for ei in np.where(alive)[0]:G.add_edge(int(E[ei,0]),int(E[ei,1]))
    comp=nx.node_connected_component(G,0)
    return {"nodes":nodes.tolist(),"links":[[int(E[ei,0]),int(E[ei,1])] for ei in np.where(alive)[0] if E[ei,0] in comp],"peaks":peak_idx}

if __name__=="__main__":
    city=json.load(open(sys.argv[1]))
    net=improve(build(city))
    json.dump(net,open(sys.argv[2],"w"))

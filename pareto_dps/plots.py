"""Figures from exported data only. No fabricated curves."""
import csv
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot(root):
    root=Path(root);dest=root/'figures';dest.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    def read(k):
        with (root/(k+'.csv')).open() as f:return list(csv.DictReader(f))
    def save(name,x,y):
        plt.xlabel(x);plt.ylabel(y);plt.tight_layout();plt.savefig(dest/(name+'.pdf'),bbox_inches='tight');plt.savefig(dest/(name+'.png'),dpi=240,bbox_inches='tight');plt.close()
    def line(rows,g,x,y,name,xlabel,ylabel,log=False,step=False):
        plt.figure(figsize=(6.5,4))
        for key in sorted({r[g] for r in rows}):
            subset=[r for r in rows if r[g]==key and r[y]!=''];xs=sorted({float(r[x]) for r in subset});ys=[median(float(r[y]) for r in subset if float(r[x])==a) for a in xs]
            if xs:(plt.step if step else plt.plot)(xs,ys,marker='o',label=key,**({'where':'post'} if step else {}))
        if log:plt.yscale('log')
        plt.legend(fontsize=7);save(name,xlabel,ylabel)
    uniform=lambda k:[r for r in read(k) if r.get('prior')=='uniform']
    line(uniform('frontier'),'trace','W_ratio','E_ratio','frontier','Worst-case / minimax','Expected / strict-minimax expected',step=True)
    line(uniform('budget'),'trace','delta_pct','saving_pct','budget','Allowed worst-case relaxation (%)','Expected-cost saving (%)',step=True)
    for y,label in [('seconds','Runtime (s)'),('candidates','Candidate count'),('peak_bytes','Peak traced bytes')]:line(read('scaling'),'method','n',y,'scaling_'+y,'Transitions',label,log=True)
    for a in (2,3,4,8):
        rows=[r for r in read('composition') if int(r['arity'])==a];line(rows,'method','P','seconds',f'composition_{a}_runtime','Labels per child','Runtime (s)',log=True);line(rows,'method','P','candidates',f'composition_{a}_candidates','Labels per child','Generated candidates',log=True)
    for y in ('W','E'):line([r for r in read('rounds') if r['feasible']=='True'],'trace','cap',y,'rounds_'+y,'Round cap',y+' cost');line(read('multiway'),'trace','arity',y,'arity_'+y,'Maximum arity',y+' cost')
    rows=uniform('matched_budget');plt.figure(figsize=(7,4));labels=sorted({r['method'] for r in rows});vals=[[float(r['saving_pct']) for r in rows if r['method']==k] for k in labels];plt.boxplot(vals,tick_labels=labels,vert=False);save('matched_budget','Expected-cost saving (%)','Baseline')
    rows=[r for r in uniform('comparison') if r['scenario']!='constant_binary'];labels=list(dict.fromkeys(r['method'] for r in rows));
    for metric in ('W_ratio','E_ratio'):
        plt.figure(figsize=(7,4.5));plt.boxplot([[float(r[metric]) for r in rows if r['method']==m] for m in labels],tick_labels=labels,vert=False);save('comparison_'+metric,'Cost / proposal cost','')
    rows=read('robustness');plt.figure(figsize=(6,4));xs=sorted({float(r['epsilon_pct']) for r in rows});
    for metric in ('nominal_regret','robust_regret','bound'):plt.plot(xs,[100*max(float(r[metric]) for r in rows if float(r['epsilon_pct'])==x) for x in xs],marker='o',label=metric)
    plt.legend();save('robustness','Uncertainty (%)','Maximum worst-case regret (%)')
    line(read('query_sensitivity'),'trace','multiplier','E','query_sensitivity','Query cost multiplier','Expected cost')
    rows=read('intervals');plt.figure(figsize=(6,4));spans=sorted({int(r['span']) for r in rows});plt.boxplot([[float(r['amortization']) for r in rows if int(r['span'])==s] for s in spans],tick_labels=spans);plt.axhline(1,ls='--',lw=1);save('terminal_amortization','Terminal span','Interval cost / sum of atomic costs')
    rows=read('regimes');eta=sorted({int(r['eta']) for r in rows});q=sorted({int(r['q']) for r in rows});plt.figure(figsize=(6,4));plt.imshow([[median(float(r['saving_pct']) for r in rows if int(r['eta'])==e and int(r['q'])==a) for e in eta] for a in q],aspect='auto',origin='lower');plt.xticks(range(len(eta)),eta);plt.yticks(range(len(q)),q);plt.colorbar(label='Expected saving (%)');save('cost_regimes','Heterogeneity parameter','Query cost')


def plot_revision(root):
    """One representative (lexicographically first) trace; all priors for budget."""
    from statistics import mean
    root=Path(root);dest=root/'figures';dest.mkdir(exist_ok=True)
    def read(k):
        with (root/(k+'.csv')).open() as f:return list(csv.DictReader(f))
    def save(fig,name):
        fig.tight_layout();fig.savefig(dest/(name+'.pdf'),bbox_inches='tight');fig.savefig(dest/(name+'.png'),dpi=240,bbox_inches='tight');plt.close(fig)
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
    rows=read('frontier');trace=min(r['trace'] for r in rows);f=sorted((r for r in rows if r['trace']==trace and r['prior']=='uniform'),key=lambda r:float(r['W']))
    fig,ax=plt.subplots(figsize=(7,4));ax.step([float(r['W']) for r in f],[float(r['E']) for r in f],where='post',label='Pareto frontier');ax.scatter([float(r['W']) for r in f],[float(r['E']) for r in f],s=14)
    for r in read('comparison'):
        if r['trace']==trace and r['prior']=='uniform' and r['scenario']!='constant_binary':ax.scatter(float(r['W']),float(r['E']),marker='x',label=r['method'])
    ax.set(xlabel='Worst-case cost (input cost units)',ylabel='Expected cost (input cost units)',title=f'Uniform prior: {trace}');ax.legend(fontsize=7);save(fig,'pareto_with_baselines')
    rows=read('budget');fig,ax=plt.subplots(figsize=(6,4))
    for prior in sorted({r['prior'] for r in rows}):
        subset=[r for r in rows if r['prior']==prior];xs=sorted({float(r['delta_pct']) for r in subset});ax.plot(xs,[mean(float(r['saving_pct']) for r in subset if float(r['delta_pct'])==x) for x in xs],marker='o',label=prior)
    ax.set(xlabel='Worst-case relaxation (%)',ylabel='Mean trace-level expected saving (%)');ax.legend();save(fig,'budget_all_priors')

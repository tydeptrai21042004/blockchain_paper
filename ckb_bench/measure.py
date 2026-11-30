"""Measure actual CKB execution. No estimated cost substitution."""
from __future__ import annotations
import csv, itertools, json, os, re, subprocess, hashlib, sys
from pathlib import Path
from . import generate_lenet_vectors as v
from .generate_merkle_vectors import canonical_leaves,build_levels,ckb_hash
from .parse_trace_logs import parse_cycles
ROOT=Path(__file__).resolve().parent
TARGET='riscv64imac-unknown-none-elf'

def proof(cuts):
    levels=build_levels(canonical_leaves());active={16+k for k in cuts};leaves={k:levels[0][k-16] for k in active};siblings={}
    for level in range(4):
        for k in sorted(active):
            if k^1 not in active:siblings[k^1]=levels[level][(k^1)-(16>>level)]
        active={k//2 for k in active}
    return leaves,siblings,levels[-1][0]

def verify_proof(leaves,siblings,root):
    if set(leaves)&set(siblings):return False
    nodes={**leaves,**siblings}
    for k in range(15,0,-1):
        if 2*k in nodes and 2*k+1 in nodes:
            if k in nodes:return False
            nodes[k]=ckb_hash(nodes[2*k]+nodes[2*k+1])
    return nodes.get(1)==root

def batch_source(cuts):
    l,s,r=proof(cuts);assert verify_proof(l,s,r)
    def arr(x):return '['+','.join(map(str,x))+']'
    def emit(name,m):return f'pub const {name}: [(usize,[u8;32]);{len(m)}] = ['+','.join(f'({k},{arr(a)})' for k,a in sorted(m.items()))+'];\n'
    return emit('LEAVES',l)+emit('PROOF',s)+f'pub const ROOT: [u8;32] = {arr(r)};\n',len(s)

def configure_vectors(model,sample):
    for i,p in enumerate(model,1):setattr(v,f'W{i}',p['weight']);setattr(v,f'B{i}',p['bias'])
    v.SHIFTS=[p['shift'] for p in model];v.INPUT=sample['input']
    states=v.build_states();assert max(range(10),key=states[-1].__getitem__)==sample['integer_prediction']
    for i in range(12):
        for j in range(i+1,13):assert v.execute_interval(states,i,j)==states[j]
    (ROOT/'src/lenet_vectors.rs').write_text(v.render_rust())
    return v.fingerprint(states)

def execute(env,log):
    env={**os.environ,**env};env['RUSTFLAGS']=(env.get('RUSTFLAGS','')+' -C passes=lower-atomic').strip()
    # Use the same locked dependency set after the first build; export Cargo.lock.
    args=['cargo','build','--manifest-path',str(ROOT/'Cargo.toml'),'--release','--target',TARGET]
    if (ROOT/'Cargo.lock').exists():args.append('--locked')
    build=subprocess.run(args,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    log.parent.mkdir(parents=True,exist_ok=True);log.with_suffix('.build.log').write_text(build.stdout)
    if build.returncode:raise RuntimeError(build.stdout)
    result=subprocess.run(['ckb-debugger','--bin',str(ROOT/'target'/TARGET/'release/cellvg-ckb-bench')],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    log.write_text(result.stdout);cycles=parse_cycles(result.stdout)
    if result.returncode or not re.search(r'Run result:\s*0(?:\s|$)',result.stdout) or cycles is None or cycles<=0:raise RuntimeError(f'CKB verification failed: {log}\n{result.stdout}')
    return cycles

def write(path,rows):
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def measure(prepared,out,span=4,max_arity=4):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);logs=out/'logs';terms=[];queries=[];provenance=[]
    first=prepared[0];configure_vectors(json.loads((first/'quantized_model.json').read_text()),json.loads(sorted(first.glob('sample_*.json'))[0].read_text()))
    for m in range(1,max_arity):
        for cuts in itertools.combinations(range(1,12),m):
            src,proof_nodes=batch_source(cuts);(ROOT/'src/batch_vectors.rs').write_text(src);tag='_'.join(map(str,cuts))
            cycles=execute({'BENCH_KIND':'batch'},logs/f'batch_{tag}.log');queries.append({'cuts':','.join(map(str,cuts)),'cycles':cycles,'proof_nodes':proof_nodes,'arity':m+1,'source':'ckb-debugger in-memory digest fixture'})
        print('Measured batch arity',m+1,flush=True)
        write(out/'queries.csv',queries)
    for d in prepared:
        model=json.loads((d/'quantized_model.json').read_text())
        for file in sorted(d.glob('sample_*.json')):
            sample=json.loads(file.read_text());name=f'{d.name}_{sample["index"]:03d}';fingerprint=configure_vectors(model,sample)
            provenance.append({'trace':name,'dataset':d.name,'sample':sample['index'],'label':sample['label'],'prediction':sample['integer_prediction'],'checkpoint_sha256':fingerprint,'model_sha256':hashlib.sha256((d/'quantized_model.json').read_bytes()).hexdigest()})
            for length in range(1,span+1):
                for i in range(13-length):
                    j=i+length;cycles=execute({'BENCH_KIND':'lenet','BENCH_START':str(i),'BENCH_END':str(j)},logs/f'{name}_{i}_{j}.log');terms.append({'trace':name,'dataset':d.name,'i':i,'j':j,'span':length,'cycles':cycles,'source':'ckb-debugger official dataset input / trained integer model'})
            write(out/'terminals.csv',terms);print('Measured',name,flush=True)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2));
    if (ROOT/'Cargo.lock').exists(): (out/'Cargo.lock').write_bytes((ROOT/'Cargo.lock').read_bytes())

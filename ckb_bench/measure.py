"""Measure actual CKB execution. No estimated cost substitution."""
from __future__ import annotations
import csv, itertools, json, os, re, subprocess, hashlib, shutil, struct
from pathlib import Path
from . import generate_lenet_vectors as v
from .generate_merkle_vectors import canonical_leaves,build_levels,ckb_hash
from .parse_trace_logs import parse_cycles
ROOT=Path(__file__).resolve().parent
TARGET='riscv64imac-unknown-none-elf'

def proof(cuts, committed_leaves=None):
    levels=build_levels(canonical_leaves() if committed_leaves is None else committed_leaves);active={16+k for k in cuts};leaves={k:levels[0][k-16] for k in active};siblings={}
    for level in range(4):
        for k in sorted(active):
            if k^1 not in active:siblings[k^1]=levels[level][(k^1)-(16>>level)]
        active={k//2 for k in active}
    return leaves,siblings,levels[-1][0]

def verify_proof(leaves,siblings,root,expected_cuts=None):
    """Validate the exact minimal proof for the 16-leaf tree.

    The caller must supply a trusted root and expected cuts for authentication
    of a particular query. Leaf digests must already bind the actual states.
    This host check does not change the compiled CKB benchmark.
    """
    from collections.abc import Mapping
    if not isinstance(leaves,Mapping) or not isinstance(siblings,Mapping):return False
    if not isinstance(root,bytes) or len(root)!=32 or not leaves:return False
    if any(type(k) is not int or not 16<=k<=28 for k in leaves):return False
    if any(type(k) is not int or not 2<=k<=31 for k in siblings):return False
    if any(not isinstance(v,bytes) or len(v)!=32 for v in (*leaves.values(),*siblings.values())):return False
    if expected_cuts is not None:
        cuts=tuple(expected_cuts)
        if (not cuts or any(type(k) is not int or not 0<=k<=12 for k in cuts)
                or len(set(cuts))!=len(cuts) or set(leaves)!={16+k for k in cuts}):return False
    active=dict(leaves);used=set()
    for _ in range(4):
        parents={}
        for k in sorted(active):
            if k//2 in parents:continue
            a,b=2*(k//2),2*(k//2)+1
            pair=[]
            for node in (a,b):
                if node in active:pair.append(active[node])
                elif node in siblings:
                    pair.append(siblings[node]);used.add(node)
                else:return False
            parents[k//2]=ckb_hash(pair[0]+pair[1])
        active=parents
    return used==set(siblings) and active=={1:root}

def batch_source(cuts):
    l,s,r=proof(cuts);assert verify_proof(l,s,r,cuts)
    def arr(x):return '['+','.join(map(str,x))+']'
    def emit(name,m):return f'pub const {name}: [(usize,[u8;32]);{len(m)}] = ['+','.join(f'({k},{arr(a)})' for k,a in sorted(m.items()))+'];\n'
    return emit('LEAVES',l)+emit('PROOF',s)+f'pub const ROOT: [u8;32] = {arr(r)};\n',len(s)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def checkpoint_leaves(states):
    """Commit to index, length and signed little-endian i32 state; distinct padding."""
    if len(states) != 13:
        raise ValueError('expected 13 checkpoints')
    leaves = [ckb_hash(b'PDS8-state\0' + struct.pack('<II', i, len(s)) +
                       struct.pack(f'<{len(s)}i', *s)) for i,s in enumerate(states)]
    return leaves + [ckb_hash(b'PDS8-pad\0' + struct.pack('<I', i)) for i in range(13,16)]


def query_cases(max_arity):
    return [c for m in range(1,max_arity) for c in itertools.combinations(range(1,12),m)]


def render_batch(cases, leaves):
    """Compile all proof fixtures once; runtime case selects the exact subset."""
    root = build_levels(leaves)[-1][0]
    def arr(x): return '['+','.join(map(str,x))+']'
    def emit(m): return '&['+','.join(f'({k},{arr(a)})' for k,a in sorted(m.items()))+']'
    rows=[]; counts=[]
    for cuts in cases:
        l,s,r=proof(cuts,leaves)
        if r != root or not verify_proof(l,s,r,cuts) or not s:
            raise ValueError('invalid multiproof fixture')
        rows.append(f'({emit(l)},{emit(s)})')
        counts.append(len(s))
    source = ('pub type Node = (usize,[u8;32]);\n'
              'pub static CASES: [(&[Node],&[Node]);'+str(len(rows))+'] = [\n'+',\n'.join(rows)+'\n];\n'
              f'pub const ROOT: [u8;32] = {arr(root)};\n')
    return source, counts, root.hex()


def configure_vectors(model,sample,span=4):
    for i,p in enumerate(model,1):
        setattr(v,f'W{i}',p['weight']);setattr(v,f'B{i}',p['bias'])
    v.SHIFTS=[p['shift'] for p in model];v.INPUT=sample['input']
    states=v.build_states()
    if max(range(10),key=states[-1].__getitem__)!=sample['integer_prediction']:
        raise ValueError('integer prediction mismatch')
    # Verify every measured interval; never replace a VM result with host costs.
    for length in range(1,span+1):
        for i in range(13-length):
            if v.execute_interval(states,i,i+length)!=states[i+length]:
                raise ValueError('host interval mismatch')
    atomic_text(ROOT/'src/lenet_vectors.rs',v.render_rust())
    return states


def build(log):
    env=os.environ.copy()
    env['RUSTFLAGS']=(env.get('RUSTFLAGS','')+' -C passes=lower-atomic').strip()
    env['CARGO_TARGET_DIR']=str(ROOT/'target')
    args=['cargo','build','--manifest-path',str(ROOT/'Cargo.toml'),'--release','--target',TARGET]
    if (ROOT/'Cargo.lock').exists():args.append('--locked')
    result=subprocess.run(args,env=env,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=1200)
    atomic_text(log,result.stdout)
    if result.returncode: raise RuntimeError(f'Cargo build failed: {log}\n{result.stdout}')
    binary=ROOT/'target'/TARGET/'release/cellvg-ckb-bench'
    if not binary.is_file():raise RuntimeError('missing compiled verifier')
    return binary


def validated_cycles(text, expected=0):
    codes=re.findall(r'^\s*Run result:\s*(-?\d+)\s*$',text,re.M)
    cycles=parse_cycles(text)
    if codes!=[str(expected)] or cycles is None or cycles<=0:
        raise ValueError(f'Expected VM exit {expected} and positive cycle count; got {text}')
    return cycles


class VM:
    def __init__(self,binary,cache=None):
        self.binary=Path(binary)
        self.debugger=Path(shutil.which('ckb-debugger') or 'ckb-debugger').resolve()
        self.identity={'schema':8,'binary_sha256':digest(binary),'debugger_sha256':digest(self.debugger),
                       'mode':'fast','script_version':'2','max_cycles':3500000000}
        self.cache=Path(cache) if cache is not None else None
        self.hits=0

    def execute(self,args,log,expected=0):
        args=list(map(str,args));log=Path(log)
        key={**self.identity,'args':args,'expected':expected}
        cachefile=None
        if self.cache is not None and expected==0:
            cachefile=self.cache/(hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()+'.json')
            if cachefile.exists():
                try:
                    record=json.loads(cachefile.read_text())
                    if record['key']==key and record['returncode']==0:
                        cycles=validated_cycles(record['log'],expected)
                        atomic_text(log,record['log']);self.hits+=1;return cycles
                except (ValueError,KeyError,TypeError):pass
        cmd=[str(self.debugger),'--mode','fast','--script-version','2','--max-cycles','3500000000','--bin',str(self.binary),'--',*args]
        result=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
        atomic_text(log,result.stdout)
        if (expected==0 and result.returncode!=0) or (expected!=0 and result.returncode!=254):
            raise RuntimeError(f'Unexpected debugger process status {result.returncode}: {log}\n{result.stdout}')
        cycles=validated_cycles(result.stdout,expected)
        if cachefile is not None:
            atomic_text(cachefile,json.dumps({'key':key,'returncode':result.returncode,'log':result.stdout}))
        return cycles


def write(path,rows):
    if not rows:raise ValueError('empty measurement table')
    import io
    f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    atomic_text(path,f.getvalue())


def smoke(out):
    """Toolchain check before dataset download/training; not experimental data."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Exercise real arithmetic paths with nonzero signed weights, inputs and
    # biases, without downloading data or using these fixtures as measurements.
    model=[{'weight':[(k % 7)-3 for k in range(n)],
            'bias':[(k % 5)-2 for k in range(b)],'shift':3}
           for n,b in [(150,6),(2400,16),(48000,120),(10080,84),(840,10)]]
    sample={'input':[(k % 31)-15 for k in range(1024)]}
    for i,p in enumerate(model,1):
        setattr(v,f'W{i}',p['weight']);setattr(v,f'B{i}',p['bias'])
    v.SHIFTS=[p['shift'] for p in model];v.INPUT=sample['input']
    sample['integer_prediction']=max(range(10),key=v.build_states()[-1].__getitem__)
    states=configure_vectors(model,sample,span=1)
    src,_,_=render_batch([(1,),(1,4),(2,6,10)],checkpoint_leaves(states))
    atomic_text(ROOT/'src/batch_vectors.rs',src)
    vm=VM(build(out/'cargo.log'))
    cases=[(['lenet',i,i+1],0) for i in range(12)]
    cases += [(['lenet',0,12],0),(['lenet',3,7],0),
              (['lenet_bad',0,1],1),(['lenet_bad',0,12],1),
              (['lenet',1,1],2),(['lenet',0,13],2)]
    cases += [(['batch',i],0) for i in range(3)]
    cases += [(['batch_bad',i],1) for i in range(3)]
    cases += [(['batch',3],2)]
    for args,code in cases:vm.execute(args,out/('_'.join(map(str,args))+'.log'),code)
    atomic_text(out/'STATUS.json',json.dumps({'status':'complete','checks':len(cases),'synthetic_preflight_only':True}))
    print('CKB preflight passed',flush=True)


def measure(prepared,out,span=4,max_arity=4,cache=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);logs=out/'logs';terms=[];queries=[];provenance=[]
    cases=query_cases(max_arity);source=None;counts=None;root=None;builds=0;hits=0;query_trace=None
    for d in prepared:
        model=json.loads((d/'quantized_model.json').read_text())
        for file in sorted(d.glob('sample_*.json')):
            sample=json.loads(file.read_text());name=f'{d.name}_{sample["index"]:03d}'
            states=configure_vectors(model,sample,span)
            fingerprint=v.fingerprint(states)
            if source is None:
                leaves=checkpoint_leaves(states);source,counts,root=render_batch(cases,leaves);query_trace=name
                atomic_text(ROOT/'src/batch_vectors.rs',source)
                atomic_text(out/'query_commitment.json',json.dumps({'trace':name,'checkpoint_sha256':fingerprint,'leaves':[x.hex() for x in leaves],'root':root,'scope':'one representative real trace; shared query costs for all traces','encoding':'PDS8-state\\0 + index u32le + length u32le + signed i32le values; PDS8-pad\\0 + index u32le'},indent=2))
            binary=build(logs/f'{name}.build.log');builds+=1;vm=VM(binary,cache)
            if not queries:
                for k,cuts in enumerate(cases):
                    tag='_'.join(map(str,cuts));cycles=vm.execute(['batch',k],logs/f'batch_{tag}.log')
                    queries.append({'cuts':','.join(map(str,cuts)),'cycles':cycles,'proof_nodes':counts[k],'arity':len(cuts)+1,'source':'ckb-debugger representative real checkpoint digest fixture','trace':query_trace})
                write(out/'queries.csv',queries)
                vm.execute(['batch_bad',0],logs/'reject_batch.log',1)
            vm.execute(['lenet_bad',0,1],logs/f'{name}.reject.log',1)
            provenance.append({'trace':name,'dataset':d.name,'sample':sample['index'],'label':sample['label'],'prediction':sample['integer_prediction'],'checkpoint_sha256':fingerprint,'model_sha256':digest(d/'quantized_model.json'),'binary_sha256':vm.identity['binary_sha256']})
            for length in range(1,span+1):
                for i in range(13-length):
                    j=i+length;cycles=vm.execute(['lenet',i,j],logs/f'{name}_{i}_{j}.log')
                    terms.append({'trace':name,'dataset':d.name,'i':i,'j':j,'span':length,'cycles':cycles,'source':'ckb-debugger official dataset input / trained integer model'})
                write(out/'terminals.csv',terms)
            hits+=vm.hits
            atomic_text(out/'provenance.json',json.dumps(provenance,indent=2))
            print('Measured',name,'builds',builds,'cache hits',hits,flush=True)
    atomic_text(out/'measurement_metadata.json',json.dumps({'builds':builds,'cache_hits':hits,'query_trace':query_trace,'query_root':root,'debugger':vm.identity['debugger_sha256'],'mode':'fast','script_version':2,'negative_tests':len(provenance)+1},indent=2))
    if (ROOT/'Cargo.lock').exists(): (out/'Cargo.lock').write_bytes((ROOT/'Cargo.lock').read_bytes())

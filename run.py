#!/usr/bin/env python3
"""Run one complete campaign; synthetic mode is explicit and never a fallback."""
import argparse,json,sys,subprocess,shutil,platform,time,hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from pareto_dps.campaign import run,synthetic,load_measured

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['real','synthetic'],default='real');p.add_argument('--out',default='results');p.add_argument('--cache',default='data_cache');p.add_argument('--measurement-cache',default=None);p.add_argument('--epochs',type=int,default=3);p.add_argument('--samples',type=int,default=10);p.add_argument('--span',type=int,default=4,choices=range(1,13));p.add_argument('--arity',type=int,default=4,choices=[4]);p.add_argument('--trials',type=int,default=30);p.add_argument('--quick',action='store_true');a=p.parse_args();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    if a.epochs<1 or a.samples<1 or a.trials<1:raise ValueError('positive epochs/samples/trials required')
    if a.mode=='real' and a.quick:raise ValueError('--quick is synthetic-only; real mode runs the full campaign')
    if any(out.iterdir()):raise ValueError('Output directory must be empty (avoid mixing runs)')
    started=time.time();meta={'arguments':vars(a),'python':sys.version,'platform':platform.platform(),'mode':a.mode};(out/'run_metadata.json').write_text(json.dumps(meta,indent=2))
    try:
        if a.mode=='real':
            for command in ('cargo','rustc','ckb-debugger'):
                if shutil.which(command) is None:raise RuntimeError(f'{command} required; see README')
                meta[command]=subprocess.check_output([command,'--version'],text=True).strip()
            if meta['ckb-debugger'].split()[-1] != '1.1.1':raise RuntimeError('ckb-debugger 1.1.1 required for V8 runtime measurement protocol')
            from benchmarks.public_data import prepare
            from ckb_bench.measure import measure, smoke
            smoke(out/'preflight')
            prepared=[prepare(name,a.cache,out/'models',epochs=a.epochs,samples=a.samples) for name in ('mnist','fashion_mnist')]
            measure(prepared,out/'measurements',span=a.span,max_arity=a.arity,cache=a.measurement_cache or Path(a.cache)/'measurements_v8');data=load_measured(out/'measurements',a.span,a.arity)
            if len(data)!=2*a.samples:raise ValueError('missing measured traces')
            meta['measurement_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (out/'measurements').glob('*.csv')}
            meta['dataset_metadata_sha256']={d.name:hashlib.sha256((d/'metadata.json').read_bytes()).hexdigest() for d in prepared}
        else:data=[(f'synthetic_{s}',synthetic(12,s,eta=50,arity=4,variable=True)) for s in range(2 if a.quick else 3)]
        run(data,out/'analysis',quick=a.quick,trials=a.trials)
        from pareto_dps.plots import plot
        plot(out/'analysis')
        from validation import validate_outputs
        validate_outputs(out,a.mode,a.samples,a.span,a.arity)
        meta['status']='complete'
    except BaseException:
        meta['status']='failed';raise
    finally:
        meta['elapsed_seconds']=time.time()-started;(out/'run_metadata.json').write_text(json.dumps(meta,indent=2));zip_path=out.parent/(out.name+('_complete' if meta.get('status')=='complete' else '_partial')+'.zip')
        with ZipFile(zip_path,'w',ZIP_DEFLATED) as z:
            for file in sorted(out.rglob('*')):
                if file.is_file():z.write(file,file.relative_to(out))
        print('Archive:',zip_path,flush=True)
if __name__=='__main__':main()

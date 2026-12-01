"""Paste this entire file into one Kaggle Python cell (Internet enabled)."""
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

REPO = 'https://github.com/tydeptrai21042004/blockchain_paper.git'
WORK = Path('/kaggle/working')
SAMPLES, EPOCHS, SPAN, TRIALS = 10, 3, 4, 30
CKB_VERSION = '1.1.1'
RUST_TARGET = 'riscv64imac-unknown-none-elf'
# Optional exact rustup toolchain override; actual rustc version is always recorded.
RUST_TOOLCHAIN = os.environ.get('PDS_RUST_TOOLCHAIN', 'stable')
WORK.mkdir(parents=True, exist_ok=True)
SESSION = Path(tempfile.mkdtemp(prefix='pareto_dps_v8_', dir=WORK))
ROOT, OUT = SESSION/'repository', SESSION/'results'
CACHE = WORK/'pareto_dps_v8_cache'
BIN = CACHE/'bin'; BIN.mkdir(parents=True, exist_ok=True)
LOG = SESSION/'execution.log'
LOG.touch()
os.environ['PATH'] = str(BIN)+os.pathsep+str(Path.home()/'.cargo/bin')+os.pathsep+os.environ['PATH']
os.environ.update(MPLBACKEND='Agg', PYTHONUNBUFFERED='1', CARGO_BUILD_JOBS='4',
                  OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')


def run(args, cwd=None):
    args = list(map(str,args))
    print('$', ' '.join(args), flush=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write('\n$ '+' '.join(args)+'\n'); f.flush()
        with subprocess.Popen(args,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,errors='replace',bufsize=1) as p:
            try:
                for line in p.stdout:
                    print(line,end='',flush=True); f.write(line); f.flush()
                code=p.wait()
            except BaseException:
                p.terminate(); p.wait(); raise
    if code: raise RuntimeError(f'Exit code {code}: {args}')


def capture(args,cwd=None):
    return subprocess.check_output(list(map(str,args)),cwd=cwd,text=True,stderr=subprocess.STDOUT).strip()


def installed_debugger():
    try:
        return bool(re.search(r'\b'+re.escape(CKB_VERSION)+r'\b',capture(['ckb-debugger','--version'])))
    except (OSError,subprocess.CalledProcessError):
        return False


def download_debugger():
    # Official release assets, checked against the SHA-256 published on GitHub.
    assets = {'x86_64':'0dee02804af46386527c8bb94c2ee63592594ca1ec952ea42ffa9df07a9f005e',
              'aarch64':'c0a320515cf3e088a08c72f205587d47c1c3a1280ddd6f1e3ce474902dc87ad5'}
    arch=platform.machine()
    if platform.system()!='Linux' or arch not in assets: raise RuntimeError('No supported Linux binary')
    name=f'ckb-debugger_v{CKB_VERSION}_{arch}-unknown-linux-gnu.tar.gz'
    url=f'https://github.com/nervosnetwork/ckb-standalone-debugger/releases/download/v{CKB_VERSION}/{name}'
    archive=SESSION/name
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=90) as response, archive.open('wb') as f: shutil.copyfileobj(response,f)
            break
        except (OSError,TimeoutError):
            if attempt==2: raise
            time.sleep(2**attempt)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=assets[arch]:
        raise RuntimeError('Official debugger archive checksum mismatch')
    with tarfile.open(archive,'r:gz') as t:
        matches=[m for m in t.getmembers() if m.isfile() and Path(m.name).name=='ckb-debugger']
        if len(matches)!=1:raise RuntimeError('Unexpected release archive layout')
        with t.extractfile(matches[0]) as src,(BIN/'ckb-debugger.tmp').open('wb') as f:shutil.copyfileobj(src,f)
    (BIN/'ckb-debugger.tmp').chmod(0o755);(BIN/'ckb-debugger.tmp').replace(BIN/'ckb-debugger')
    if not installed_debugger():raise RuntimeError('Official binary not executable or wrong version')


def ensure_tools():
    # Do not run apt-get on a working Kaggle image; no mandatory LLVM installation.
    if not shutil.which('git'):raise RuntimeError('git is required')
    if not shutil.which('rustup'):
        run(['bash','-o','pipefail','-c',"curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"])
    run(['rustup','toolchain','install',RUST_TOOLCHAIN,'--profile','minimal'])
    os.environ['RUSTUP_TOOLCHAIN']=RUST_TOOLCHAIN
    run(['rustup','target','add',RUST_TARGET,'--toolchain',RUST_TOOLCHAIN])
    if not installed_debugger():
        try:download_debugger()
        except Exception as exc:
            if 'checksum mismatch' in str(exc):raise
            print('Prebuilt debugger unavailable:',exc,flush=True)
            # Source fallback only; requires host C toolchain already installed.
            if not (shutil.which('cc') and shutil.which('pkg-config')):
                raise RuntimeError('Prebuilt download failed and host build tools are missing; enable Internet or supply the official binary') from exc
            run(['cargo','install','ckb-debugger','--version',CKB_VERSION,'--locked','--force','--root',str(CACHE)])
    if not installed_debugger():raise RuntimeError('ckb-debugger version validation failed')
    for cmd in (['rustc','--version'],['cargo','--version'],['ckb-debugger','--version']):run(cmd)


def package(status, metadata):
    destination=WORK/f'{SESSION.name}_{status}.zip'
    with ZipFile(destination,'w',ZIP_DEFLATED) as z:
        for file in sorted(OUT.rglob('*')):
            if file.is_file():z.write(file,file.relative_to(OUT))
        z.write(LOG,'execution.log')
        z.writestr('kaggle_metadata.json',json.dumps(metadata,indent=2))
        for name in ('README.md','THEORY_AND_BASELINES.md','VALIDATION.json'):
            if (ROOT/name).is_file():z.write(ROOT/name,'documentation/'+name)
    with ZipFile(destination) as z:
        if z.testzip() is not None:raise RuntimeError('ZIP integrity failure')
    print('Results:',destination,flush=True)
    try:
        from IPython.display import display, FileLink
        display(FileLink(os.path.relpath(destination,Path.cwd())))
    except ImportError:pass


def main():
    start=time.time(); metadata={'repository':REPO,'mode':'real','status':'running',
        'epochs':EPOCHS,'samples':SAMPLES,'span':SPAN,'trials':TRIALS}
    try:
        run(['git','clone','--depth','1',REPO,ROOT])
        metadata['git_commit']=capture(['git','rev-parse','HEAD'],ROOT)
        if not (ROOT/'ckb_bench/measure.py').is_file() or 'def smoke(' not in (ROOT/'ckb_bench/measure.py').read_text():
            raise RuntimeError('Apply the V8 patch to GitHub before running this cell')
        ensure_tools()
        metadata.update(rustc=capture(['rustc','--version']),cargo=capture(['cargo','--version']),debugger=capture(['ckb-debugger','--version']))
        run([sys.executable,'-m','pip','install','-r','requirements.txt'],ROOT)
        run([sys.executable,'-m','unittest','discover','-s','tests','-v'],ROOT)
        run([sys.executable,'run.py','--mode','real','--out',OUT,'--cache',CACHE/'datasets',
             '--measurement-cache',CACHE/'measurements','--epochs',EPOCHS,'--samples',SAMPLES,'--span',SPAN,'--trials',TRIALS],ROOT)
        result=json.loads((OUT/'run_metadata.json').read_text())
        if result.get('status')!='complete' or result.get('mode')!='real':raise RuntimeError('Real campaign incomplete')
        metadata['status']='complete'
    except BaseException as exc:
        metadata.update(status='failed',error=repr(exc));raise
    finally:
        metadata['elapsed_seconds']=time.time()-start
        package('complete' if metadata['status']=='complete' else 'partial',metadata)

if __name__=='__main__':main()

# Run as one Kaggle Python cell after replacing the GitHub repository.
import os,sys,subprocess,shutil
from pathlib import Path
from IPython.display import FileLink,display

REPO='https://github.com/tydeptrai21042004/block_chain_paper.git'
WORK=Path('/kaggle/working');ROOT=WORK/'pareto_dps_project';OUT=WORK/'pareto_dps_results'
SAMPLES=10;EPOCHS=3;SPAN=4;TRIALS=30
os.environ['PATH']=str(Path.home()/'.cargo/bin')+':'+os.environ['PATH']
os.environ['MPLBACKEND']='Agg';os.environ['PYTHONUNBUFFERED']='1';os.environ['CARGO_BUILD_JOBS']='4'
WORK.mkdir(parents=True,exist_ok=True)
if ROOT.exists() or OUT.exists():raise RuntimeError('Remove or rename existing project/output directories before starting a fresh run.')

def run(args,cwd=None):subprocess.run(args,cwd=cwd,check=True)
run(['git','clone','--depth','1',REPO,str(ROOT)])
for file in ('run.py','pareto_dps/campaign.py','benchmarks/public_data.py','ckb_bench/measure.py'):
    if not (ROOT/file).is_file():raise RuntimeError('Upload the complete standalone V7 project first: '+file)
run(['git','rev-parse','HEAD'],ROOT)
if not shutil.which('rustup'):
    run(['bash','-o','pipefail','-c',"curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"])
run(['rustup','toolchain','install','stable','--profile','minimal']);run(['rustup','default','stable']);run(['rustup','target','add','riscv64imac-unknown-none-elf'])
if not shutil.which('ckb-debugger') or '1.1.1' not in subprocess.check_output(['ckb-debugger','--version'],text=True):
    run(['cargo','install','ckb-debugger','--version','1.1.1','--locked','--force'])
run([sys.executable,'-m','pip','install','-r','requirements.txt'],ROOT)
run([sys.executable,'-m','unittest','discover','-s','tests','-v'],ROOT)
try:
    run([sys.executable,'run.py','--mode','real','--out',str(OUT),'--cache',str(WORK/'dataset_cache'),'--samples',str(SAMPLES),'--epochs',str(EPOCHS),'--span',str(SPAN),'--trials',str(TRIALS)],ROOT)
finally:
    for name in ('pareto_dps_results_complete.zip','pareto_dps_results_partial.zip'):
        if (WORK/name).exists():display(FileLink(name))

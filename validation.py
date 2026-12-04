"""Fail closed if any expected output is absent or incomplete."""
import csv, itertools, json
from pathlib import Path

TABLES=('exactness','comparison','matched_budget','frontier','budget','paths','rounds','robustness','scaling','composition','regimes','intervals','multiway','query_sensitivity')

def read(path):
    with Path(path).open() as f:return list(csv.DictReader(f))

def validate_outputs(out,mode,samples,span,arity):
    out=Path(out);analysis=out/'analysis'
    status=json.loads((analysis/'STATUS.json').read_text())
    if status.get('status')!='complete':raise ValueError('Incomplete analysis')
    counts={name:len(read(analysis/(name+'.csv'))) for name in TABLES}
    if not all(counts.values()) or status.get('rows')!=counts:raise ValueError('Empty/inconsistent analysis table')
    if mode=='real' and status.get('trace_sources')!=['public_dataset_ckb']:raise ValueError('Unexpected real trace source')
    if not list(analysis.rglob('*.pdf')) or not list(analysis.rglob('*.png')):raise ValueError('Missing figures')
    if mode=='real':
        from pareto_dps.campaign import load_measured
        from ckb_bench.measure import validated_cycles
        m=out/'measurements'; traces=load_measured(m,span,arity)
        expected=set()
        for dataset in ('mnist','fashion_mnist'):
            meta=json.loads((out/'models'/dataset/'metadata.json').read_text())
            if len(meta['sample_indices'])!=samples:raise ValueError('Wrong sample count')
            expected.update(f'{dataset}_{index:03d}' for index in meta['sample_indices'])
        if {name for name,_ in traces}!=expected:raise ValueError('Wrong trace identities')
        for row in read(m/'terminals.csv'):
            log=m/'logs'/f'{row["trace"]}_{row["i"]}_{row["j"]}.log'
            if validated_cycles(log.read_text())!=int(row['cycles']):raise ValueError('Terminal log mismatch')
        for row in read(m/'queries.csv'):
            log=m/'logs'/('batch_'+row['cuts'].replace(',','_')+'.log')
            if validated_cycles(log.read_text())!=int(row['cycles']):raise ValueError('Query log mismatch')
        for name in expected:validated_cycles((m/'logs'/f'{name}.reject.log').read_text(),1)
        validated_cycles((m/'logs'/'reject_batch.log').read_text(),1)
        if json.loads((out/'preflight'/'STATUS.json').read_text()).get('status')!='complete':raise ValueError('Missing preflight')
        if json.loads((m/'measurement_metadata.json').read_text())['builds']!=len(expected):raise ValueError('Wrong measurement build count')
        if not (m/'Cargo.lock').is_file():raise ValueError('Missing Cargo.lock')
    (out/'output_validation.json').write_text(json.dumps({'status':'complete','mode':mode,'table_rows':counts},indent=2))


def validate_revision(root,traces):
    root=Path(root);s=json.loads((root/'security_summary.json').read_text())
    if s.get('status')!='complete' or s.get('traces')!=traces:raise ValueError('incomplete revision audit')
    for name,key,flag in [('security_audit','policy_checks','valid'),('budget_round_validation','budget_round_checks','match'),('minimax_tiebreak_audit','minimax_checks','same_minimax')]:
        rows=read(root/(name+'.csv'))
        if not rows or len(rows)!=s[key] or any(r[flag]!='True' for r in rows):raise ValueError('invalid revision table '+name)
    routes=read(root/'routing_validation.csv')
    if sum(int(r['cases']) for r in routes)!=s['routing_checks'] or any(r['cases']!=r['passed'] for r in routes):raise ValueError('routing audit mismatch')
    if len(json.loads((root/'policy_certificates.json').read_text()))!=s['policy_checks']:raise ValueError('missing policy certificate')
    for name in ('pareto_with_baselines','budget_all_priors'):
        for ext in ('pdf','png'):
            if not (root/'figures'/f'{name}.{ext}').is_file():raise ValueError('missing revision figure')

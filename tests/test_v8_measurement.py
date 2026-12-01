import itertools,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from ckb_bench.measure import (checkpoint_leaves,proof,verify_proof,query_cases,
                               render_batch,validated_cycles,VM,smoke)

class MeasurementTests(unittest.TestCase):
    def test_checkpoint_commitments_and_all_proofs(self):
        states=[[i,-i] for i in range(13)]
        leaves=checkpoint_leaves(states)
        self.assertEqual(len(set(leaves)),16)
        changed=[list(s) for s in states];changed[4][0]+=1
        self.assertNotEqual(leaves[4],checkpoint_leaves(changed)[4])
        cases=query_cases(4)
        self.assertEqual(len(cases),231)
        source,counts,root=render_batch(cases,leaves)
        self.assertEqual(len(counts),231)
        self.assertIn('CASES: [(&[Node],&[Node]);231]',source)
        for case in cases:
            l,s,r=proof(case,leaves)
            self.assertEqual(r.hex(),root)
            self.assertTrue(verify_proof(l,s,r))
            k=next(iter(s));s[k]=bytes([s[k][0]^1])+s[k][1:]
            self.assertFalse(verify_proof(l,s,r))

    def test_log_validation(self):
        self.assertEqual(validated_cycles('Run result: 0\nAll cycles: 1234(1.2K)\n'),1234)
        self.assertEqual(validated_cycles('Run result: 1\nAll cycles: 10\n',1),10)
        for log in ('Run result: 1\nAll cycles: 9','Run result: 0\nAll cycles: 0','All cycles: 10','Run result: 0\nRun result: 1\nAll cycles: 10'):
            with self.assertRaises(ValueError):validated_cycles(log)

    def test_cache_identity_and_negative_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); binary=p/'binary';binary.write_bytes(b'elf'); debugger=p/'ckb-debugger';debugger.write_bytes(b'debugger')
            good=SimpleNamespace(returncode=0,stdout='Run result: 0\nAll cycles: 500\n')
            bad=SimpleNamespace(returncode=254,stdout='Run result: 1\nAll cycles: 501\n')
            with patch('ckb_bench.measure.shutil.which',return_value=str(debugger)),patch('ckb_bench.measure.subprocess.run',return_value=good) as call:
                vm=VM(binary,p/'cache')
                self.assertEqual(vm.execute(['lenet',0,1],p/'first.log'),500)
                self.assertEqual(vm.execute(['lenet',0,1],p/'second.log'),500)
                self.assertEqual(call.call_count,1)
                self.assertEqual(vm.hits,1)
                self.assertEqual(call.call_args.args[0][-4:],['--','lenet','0','1'])
                vm.execute(['lenet',1,2],p/'third.log');self.assertEqual(call.call_count,2)
                binary.write_bytes(b'changed');VM(binary,p/'cache').execute(['lenet',0,1],p/'fourth.log');self.assertEqual(call.call_count,3)
                call.return_value=bad
                vm.execute(['lenet_bad',0,1],p/'negative.log',1);vm.execute(['lenet_bad',0,1],p/'negative2.log',1)
                self.assertEqual(call.call_count,5)
                with self.assertRaises(RuntimeError):vm.execute(['lenet',2,3],p/'failed.log')

class RustPreflightTests(unittest.TestCase):
    def test_preflight_fixture_and_case_coverage(self):
        # Host-only regression: verify fixture generation and case coverage.
        # Actual VM execution is tested separately by test_compiled_verifier.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'contract';out=Path(tmp)/'out'
            with patch('ckb_bench.measure.ROOT',root), \
                 patch('ckb_bench.measure.build',return_value=root/'test.elf'), \
                 patch('ckb_bench.measure.VM') as cls:
                smoke(out)
            self.assertTrue((root/'src/lenet_vectors.rs').is_file())
            self.assertIn('CASES: [(&[Node],&[Node]);3]',
                          (root/'src/batch_vectors.rs').read_text())
            calls=cls.return_value.execute.call_args_list
            self.assertEqual(len(calls),25)
            self.assertEqual(sum(c.args[2]==0 for c in calls),17)
            self.assertEqual(sum(c.args[2]==1 for c in calls),5)
            self.assertEqual(sum(c.args[2]==2 for c in calls),3)
            self.assertEqual(json.loads((out/'STATUS.json').read_text())['checks'],25)

    @unittest.skipUnless(os.environ.get('PDS_REAL_VM_TEST') == '1',
                         'set PDS_REAL_VM_TEST=1 with Rust and CKB debugger installed')
    def test_compiled_verifier(self):
        # Never mock Cargo or debugger: this test must compile and run real ELF.
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            smoke(out)
            status=json.loads((out/'STATUS.json').read_text())
            self.assertEqual(status['status'],'complete')
            self.assertEqual(status['checks'],25)
            self.assertTrue(status['synthetic_preflight_only'])

if __name__=='__main__':unittest.main()

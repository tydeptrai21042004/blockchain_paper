import itertools,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from ckb_bench.measure import (checkpoint_leaves,proof,verify_proof,query_cases,
                               render_batch,validated_cycles,VM)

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

if __name__=='__main__':unittest.main()

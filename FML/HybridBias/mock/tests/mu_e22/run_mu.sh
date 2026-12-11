#!/bin/bash
# euclid22: mu(a) test (patched throwaway GADGET-4 copy), same ICs and settings as exactout_e22 (GR), then FoF/SUBFIND per snapshot
T=/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests
$T/run_test.sh $T/mu_e22 64 $T/mu_e22/Gadget4
cd $T/mu_e22 && cp param_post.txt param.txt
for s in 0 1 2; do mpirun -np 64 $T/base_e22/Gadget4 param.txt 3 $s > postfof_$s.log 2>&1; done
cp param_run.txt param.txt
rm -rf "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests/mu_e22/restartfiles"
echo done > $T/mu_e22/all_done.txt

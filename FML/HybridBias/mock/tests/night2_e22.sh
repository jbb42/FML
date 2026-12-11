#!/bin/bash
# euclid22, after the 512^3 / 128 tasks / 440 MB run: the two ways of getting outputs exactly at z = 1, 0.5, 0, then
# (only if the 440 MB run failed) 512^3 / 128 tasks / 3500 MB as timing reference
while pgrep -u jonasbbe -f "[n]ight_e22.sh" > /dev/null; do sleep 60; done
# (a) OUTPUT_NON_SYNCHRONIZED_ALLOWED, then FoF/SUBFIND on each snapshot
/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/run_test.sh /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/exactout_e22 64 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/exactout_e22/Gadget4
cd /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/exactout_e22 && cp param_run.txt param.txt.run && cp param_post.txt param.txt
for s in 0 1 2; do /usr/bin/time -v mpirun -np 64 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/base_e22/Gadget4 param.txt 3 $s > postfof_$s.log 2> postfof_time_$s.log; done
cp param_run.txt param.txt; rm -f param.txt.run
rm -rf "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests/exactout_e22/restartfiles"
# (b) synchronisation points on the outputs (TimeBegin = 2^(-256/41))
/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/run_test.sh /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/syncout_e22 64 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/base_e22/Gadget4
rm -rf "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests/syncout_e22/restartfiles"
# Timing reference only if the 440 MB run did not finish
if ! grep -q "exit 0" /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/n512_t128_mem440_e22/status.txt || ! grep -q "endrun called" /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/n512_t128_mem440_e22/run.log; then
  /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/run_test.sh /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/n512_t128_mem3500_e22 128 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/n512_build/Gadget4
  rm -rf "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests/n512_t128_mem3500_e22/restartfiles"
fi

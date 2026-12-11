#!/bin/bash
# euclid22, after the mu test: (1) patched code with w0 = -1, wa = 0 on the Planck setup for a few steps (must match
# exactout_e22), (2) mock-1 cosmology with w0 = -0.9, wa = -0.2, then FoF/SUBFIND at z = 0
while [ ! -f /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/mu_e22/all_done.txt ]; do sleep 30; done
/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/run_test.sh /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/w0wa_check_e22 64 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/w0wa_e22/Gadget4
rm -rf "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests/w0wa_check_e22"
/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/run_test.sh /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/w0wa_e22 64 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/w0wa_e22/Gadget4
cd /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/w0wa_e22 && mpirun -np 64 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/w0wa_e22/post/Gadget4 param_post.txt 3 5 > postfof_5.log 2>&1
rm -rf "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests/w0wa_e22/restartfiles"
echo done > /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/w0wa_e22/all_done.txt

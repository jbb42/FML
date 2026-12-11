#!/bin/bash
# euclid21: mock-1 cosmology with w0 = -1, wa = 0 (patched code), the reference for w0wa_e22; then FoF/SUBFIND at z = 0
/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/run_test.sh /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/lcdm_mock1_e21 64 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/lcdm_mock1_e21/Gadget4
cd /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/lcdm_mock1_e21 && mpirun -np 64 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/lcdm_mock1_e21/post/Gadget4 param_post.txt 3 5 > postfof_5.log 2>&1
rm -rf "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests/lcdm_mock1_e21/restartfiles"
echo done > /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/lcdm_mock1_e21/all_done.txt

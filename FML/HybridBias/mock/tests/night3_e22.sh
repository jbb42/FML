#!/bin/bash
# euclid22, after night2_e22.sh: stricter force accuracy (256^3), then mass resolution 8x finer (512^3 in 256 Mpc/h)
while pgrep -u jonasbbe -f "[n]ight2_e22.sh" > /dev/null; do sleep 60; done
/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/run_test.sh /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/forceacc_e22 64 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/base_e22/Gadget4
rm -rf "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests/forceacc_e22/restartfiles"
/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/run_test.sh /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/res512_L256_e22 128 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/n512_build/Gadget4
rm -rf "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests/res512_L256_e22/restartfiles"

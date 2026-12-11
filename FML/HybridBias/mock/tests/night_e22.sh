#!/bin/bash
# euclid22: SUBFIND on an existing snapshot (128 tasks), then 512^3 with 128 tasks at 1/8 of the production memory per task
/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/run_test.sh /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/postsubfind_e22 128 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/base_e22/Gadget4 3 2
/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/run_test.sh /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/n512_t128_mem440_e22 128 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/n512_build/Gadget4
rm -rf /mn/stornext/d8/data/jonasbbe/gadget_mock/tests/n512_t128_mem440_e22/restartfiles

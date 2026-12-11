#!/bin/bash
# euclid21, after FMM: 512^3 with 64 tasks at 1/8 of the production memory per task (875 MB), ~12 h
until grep -q exit /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/fmm_e21/status.txt 2>/dev/null; do sleep 60; done
/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/run_test.sh /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/n512_t64_mem875_e21 64 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/n512_build_e21/Gadget4
rm -rf "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests/n512_t64_mem875_e21/restartfiles"

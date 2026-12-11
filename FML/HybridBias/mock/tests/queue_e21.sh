#!/bin/bash
# euclid21: stricter time steps (accuracy reference), then FMM; 64 tasks each
/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/run_test.sh /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/strict_e21 64 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/../L256_N256/Gadget4
/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/run_test.sh /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/fmm_e21 64 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/fmm_e21/Gadget4

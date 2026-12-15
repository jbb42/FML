#!/bin/bash
# euclid22: waits for production run 1 (L1024_N1024/status.txt "done"), then compact halo catalogues, quick-look figures
# and the HOD galaxies with P_gg, P_gm, P_mm at every output. Log: L1024_N1024/analysis.log
RUN=/mn/stornext/d8/data/jonasbbe/gadget_mock/L1024_N1024
export OMP_NUM_THREADS=16
until grep -qE "done;|did not finish" /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/L1024_N1024/status.txt || [ -e /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/L1024_N1024/STOPPED ]; do sleep 300; done
grep -q "done;" /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/L1024_N1024/status.txt || { echo "$(date +%F\ %T) production did not finish: no analysis"; exit 1; }
echo "$(date +%F\ %T) start"
python3 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/analysis/halo_catalogue.py $RUN
python3 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/analysis/quicklook.py $RUN /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/L1024_N1024/figures
python3 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/analysis/hod_pgg.py $RUN --ngrid 512
mkdir -p /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/L1024_N1024/results
cp $RUN/galaxies/pk_z*.txt /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/L1024_N1024/figures/halo_numbers.txt /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/L1024_N1024/results/
cp $RUN/galaxies/pk_galaxies.png /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/L1024_N1024/figures/
echo "$(date +%F\ %T) done"

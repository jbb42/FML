USE_MPI ?= true
USE_OMP ?= false
USE_FFTW ?= false
USE_LUA ?= true
TARGETS := hod
include ../../Makefile.config
FML_MODULES := Global GadgetUtils
hod: Main.o Global.o GadgetUtils.o
	$(LINK_EXE)

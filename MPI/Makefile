# Usage:
#   make seq    -> builds the ORIGINAL sequential version with gcc (executable: exec_seq)
#   make mpi    -> builds the MPI version with mpicc            (executable: exec_mpi)
#   make epoch  -> builds the MPI version that only communicates at the end of
#                  each epoch, COMM_EPOCH                       (executable: exec_epoch)
#   make clean  -> removes the executables
#
# exec_seq is only used to measure the reference time BEFORE we add MPI calls,
# because once the code contains MPI functions it can only be built with mpicc.

CC     = gcc
MPICC  = mpicc
CFLAGS = -Ofast
LIBS   = -lm

SRC = main.c common/common.c configuration/config.c layer/layer.c \
      randomizer/randomizer.c initialize/initialize.c training/training.c

seq: $(SRC)
	$(CC) $(CFLAGS) $(SRC) -o exec_seq $(LIBS)

mpi: $(SRC)
	$(MPICC) $(CFLAGS) $(SRC) -o exec_mpi $(LIBS)

# -DCOMM_EPOCH makes main() call train_neural_net_epoch()
epoch: $(SRC)
	$(MPICC) $(CFLAGS) -DCOMM_EPOCH $(SRC) -o exec_epoch $(LIBS)

clean:
	rm -f exec_seq exec_mpi exec_epoch exec

.PHONY: seq mpi epoch clean

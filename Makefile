# Build the sequential reference and the OpenMP version
# (same flags for both, so the results can be compared line by line)
CC     = gcc
CFLAGS = -O3 -Wall

all: evolution_seq evolution_omp

evolution_seq: evolution_seq.c
	$(CC) $(CFLAGS) $< -o $@ -lm

evolution_omp: evolution_omp.c
	$(CC) $(CFLAGS) -fopenmp $< -o $@ -lm

clean:
	rm -f evolution_seq evolution_omp

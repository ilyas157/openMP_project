#!/bin/bash
#SBATCH -J evolution_omp
#SBATCH -o evolution_%j.out
#SBATCH -e evolution_%j.err
#SBATCH -N 1                 # one node
#SBATCH -n 1                 # one task (one process)
#SBATCH -c 64                # 64 cores for the OpenMP threads (one full FT3 node)
#SBATCH --mem=32G
#SBATCH -t 02:00:00

# Compile on the compute node
module load gcc 2>/dev/null   # if this fails, the system gcc is used
make clean && make || exit 1
gcc --version | head -1
lscpu | grep -E "Model name|Socket|Core|NUMA node\(s\)"

# Thread placement: one thread per core, threads close together
export OMP_PLACES=cores
export OMP_PROC_BIND=close

TESTS=(
 "502 401 1000 1000 0.041 10.22 73492 42423 19563 105 3 42 104 87 0.4 50.22"
 "7003 5931 200 1000 0.01 6.56 1985 7634 43294 119 3400 2202 1500 1202 0.4 0.002"
 "20000 15000 5 1000 0.000001 100.22 3492 42423 71963 10"
 "4000 4000 500 100000 0.02 10 3 4 5 500000 100 100 1000 1000 0.1 30"
)
THREADS="1 2 4 8 16 32 64"
REPEAT=${REPEAT:-3}          # runs per configuration (the script keeps the best one later)

for n in 0 1 2 3; do
  t=$((n+1))
  for r in $(seq $REPEAT); do
    echo "=== TEST $t SEQ RUN $r"
    ./evolution_seq ${TESTS[$n]}
  done
  for th in $THREADS; do
    export OMP_NUM_THREADS=$th
    for r in $(seq $REPEAT); do
      echo "=== TEST $t THREADS $th RUN $r"
      ./evolution_omp ${TESTS[$n]}
    done
  done
done

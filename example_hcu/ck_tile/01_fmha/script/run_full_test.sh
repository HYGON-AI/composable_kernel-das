#!/bin/bash 
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Build tile_example_fmha_fwd and tile_example_fmha_bwd first. From the
# build directory, pass the path to this script in the source tree, e.g.
# bash ../example_hcu/ck_tile/01_fmha/script/run_full_test.sh <env> <branch> <host> <gpu_arch>
# The smoke tests and benchmarks search the current directory for executables.
# This suite logs ROCm tool versions. For HCU validation, see the Python
# commands in example_hcu/ck_tile/01_fmha/README.md.

set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

#get the command line arguments:
export env_type=$1
echo 'Environment type: ' $env_type
export branch=$2
echo 'Branch name: ' $branch
export host_name=$3
echo 'Host name: ' $host_name
export GPU_arch=$4
echo 'GPU_arch: ' $GPU_arch

function print_log_header(){
	rm -f $1;
	echo 'On branch ' $3 &> $1;
	echo 'Node name: ' $4 >> $1;
	#get GPU_arch and number of compute units from rocminfo
	echo -n "GPU_arch: " >> $1; rocminfo | grep "Name:" | grep "gfx" >> $1;
	rocminfo | grep "Compute Unit:" >> $1;
	hipcc --version | grep -e 'HIP version'  >> $1;
	echo 'Environment type: ' $2 >> $1;
	/opt/rocm/bin/amdclang++ --version | grep -e 'InstalledDir' >> $1;
}

#run verification tests
time bash "$script_dir/smoke_test_fwd.sh"
time bash "$script_dir/smoke_test_bwd.sh"

#run performance benchmarks
export fmha_fwd_log="perf_fmha_fwd_$GPU_arch.log"
print_log_header $fmha_fwd_log $env_type $branch $host_name
time bash "$script_dir/../benchmarks/benchmark_fwd.sh" 2>&1 | tee -a $fmha_fwd_log

export fmha_bwd_log="perf_fmha_bwd_$GPU_arch.log"
print_log_header $fmha_bwd_log $env_type $branch $host_name
time bash "$script_dir/../benchmarks/benchmark_bwd.sh" 2>&1 | tee -a $fmha_bwd_log


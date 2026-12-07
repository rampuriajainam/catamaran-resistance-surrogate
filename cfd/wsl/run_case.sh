#!/bin/bash
# Run interFoam in parallel on a meshed case. Usage: run_case.sh <case> [nProcs] [endTime]
source /usr/lib/openfoam/openfoam2112/etc/bashrc
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
cd /root/runs/${1:?case} || exit 1
NP=${2:-8}
. ${WM_PROJECT_DIR}/bin/tools/RunFunctions
foamDictionary -entry numberOfSubdomains -set $NP system/decomposeParDict
foamDictionary -entry method -set scotch system/decomposeParDict
[ -n "$3" ] && foamDictionary -entry endTime -set $3 system/controlDict
rm -rf 0 processor* postProcessing log.setFields log.decomposePar log.renumberMesh log.interFoam
restore0Dir
runApplication setFields
runApplication decomposePar
runParallel renumberMesh -overwrite
runParallel interFoam

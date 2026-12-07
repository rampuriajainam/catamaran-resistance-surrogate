#!/bin/bash
# Run a case started from another case's converged flow (or setFields). Used for the free
# sinkage/trim runs and for restarts. Usage: run_free.sh <free_case> [fixed_case] [nProcs]
# With a fixed_case, the flow starts from that case's converged (latest) solution via mapFields;
# without one it starts from setFields like the tutorial.
source /usr/lib/openfoam/openfoam2112/etc/bashrc
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
. ${WM_PROJECT_DIR}/bin/tools/RunFunctions
FREE=/root/runs/${1:?free case}; FIX=${2:+/root/runs/$2}; NP=${3:-8}
if [ -n "$FIX" ]; then
    cd $FIX || exit 1
    rm -f log.reconstructPar
    runApplication reconstructPar -latestTime
fi
cd $FREE || exit 1
rm -rf 0 processor* postProcessing log.*
[ -d constant/polyMesh ] || cp -r /root/runs/molland5b_fn030/constant/polyMesh constant/
restore0Dir
if [ -n "$FIX" ]; then
    runApplication mapFields $FIX -consistent -sourceTime latestTime
    # mapFields renames fields the source lacks (pointDisplacement) and copies LTS-only ones
    rm -f 0/*.unmapped 0/rDeltaT 0/yPlus
    cp 0.orig/pointDisplacement 0/
else
    runApplication setFields
fi
foamDictionary -entry numberOfSubdomains -set $NP system/decomposeParDict
foamDictionary -entry method -set scotch system/decomposeParDict
runApplication decomposePar
runParallel renumberMesh -overwrite
runParallel interFoam

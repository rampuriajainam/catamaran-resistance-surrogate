#!/bin/bash
# Mesh a case made by make_case.py: same steps as the DTCHull Allrun, up to snappy + checkMesh.
source /usr/lib/openfoam/openfoam2112/etc/bashrc
cd /root/runs/${1:-molland5b_fn030} || exit 1
. ${WM_PROJECT_DIR}/bin/tools/RunFunctions
rm -f log.*
runApplication surfaceFeatureExtract
runApplication blockMesh
for i in 1 2 3 4 5 6; do
    runApplication -s "$i" topoSet -dict system/topoSetDict.${i}
    runApplication -s "$i" refineMesh -dict system/refineMeshDict -overwrite
done
runApplication snappyHexMesh -overwrite
runApplication checkMesh
grep -E "cells:|Max non-orth|Max skew|Mesh OK|Failed" log.checkMesh
grep -A6 "Extruding" log.snappyHexMesh | tail -8
grep -B2 -A10 "Layer mesh" log.snappyHexMesh | grep -E "hull|patch" | head -5

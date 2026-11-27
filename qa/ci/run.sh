#!/usr/bin/env bash
# Copyright (c) 2018-2026, NVIDIA CORPORATION. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
# Runs NVIDIA's qa/L0_* tests against a Triton image, one container per test.
#
# Usage: IMAGE=<registry/name:tag> WORK=<dir> [LIST=<list file>] [PIP_INDEX=<url>] [QA_GPU=0] [TEST_TIMEOUT=<s>] \
#        [CONTAINER_PREFIX=<name prefix>] qa/ci/run.sh
# The qa tree under test is the one this script lives in; LIST defaults to cpu.txt next to it.
#
# List lines: "<L0_dir> [VAR=value ...]"; '#' starts a comment. The VARs are exported before test.sh runs.
# QA_TAG=<x> names the result <dir>.<x>; QA_MEM=<size> caps the container's memory (default 6g). With QA_GPU=0 (the
# default, Jenkins agents have no GPU) containers get no GPU and TRITON_SERVER_CPU_ONLY=1, which the QA scripts honour.
#
# A list entry whose test directory is absent from this tree is reported as skipped, not failed.
# qa/ci/hooks/<L0_dir>.sh, when present, is sourced in the test directory before test.sh runs, to adapt the container
# copy of a test to this environment (no GPU, ONNX-only models); each hook says what it changes and why.
#
# The ONNX models the tests read from /data/inferenceserver/<version> are generated first with the QA tree's own
# qa/common/gen_qa_*.py, so they always match the scripts under test. TEST_REPO_ARCH=iopoolon selects a copy with
# io_pooling=true injected into every config: io_pooling is opt-in, so the plain tree runs the legacy path.
#
# Results: $WORK/results/<dir>[.<tag>]/{rc,test.out,files/*} and $WORK/results/junit.xml (one case per list line).
# Exits non-zero only when the setup fails; test failures are reported through the JUnit file.
set -u

: "${IMAGE:?}" "${WORK:?}"
HERE=$(cd "$(dirname "$0")" && pwd)
QA_SRC=$(dirname "$HERE")
LIST=${LIST:-$HERE/cpu.txt}
PIP_INDEX=${PIP_INDEX:-https://filer-pypi.crto.in/simple/}
QA_GPU=${QA_GPU:-0}
TEST_TIMEOUT=${TEST_TIMEOUT:-3600}
RESULTS=$WORK/results
CONTAINER_PREFIX=${CONTAINER_PREFIX:-qa-local-}
mkdir -p "$WORK/pylib" "$WORK/data" "$RESULTS"

GPU_ARGS=()
CPU_ONLY_EXPORT="export TRITON_SERVER_CPU_ONLY=1;"
if [ "$QA_GPU" = 1 ]; then
    GPU_ARGS=(--gpus all)
    CPU_ONLY_EXPORT=""
fi

# --- Setup: client dependencies and QA models, built with the image's own Python. ---
# A cancelled or timed-out run must not leave containers behind: docker run --rm only removes them once they exit, and
# killing the client does not stop a container whose PID 1 is bash. Both docker runs are therefore backgrounded and
# waited for: bash runs a pending trap immediately when interrupted in 'wait', but not while waiting for a foreground
# child, which would delay the cleanup by one test.
# A container can be created while the cleanup runs (docker run not returned yet), and the removal then fails; retry a
# few seconds so that a cancelled run cannot leave one behind.
# shellcheck disable=SC2329  # invoked by the traps below
cleanup_containers() {
    for _ in 1 2 3 4 5; do
        ids=$(docker ps -aq --filter "name=^${CONTAINER_PREFIX}" 2>/dev/null)
        [ -z "$ids" ] && return 0
        # shellcheck disable=SC2086  # one argument per container id
        docker rm -f $ids > /dev/null 2>&1
        sleep 1
    done
    return 0
}
# 128 + the signal number. Without the exit, a cancellation is consumed by the trap and the loop goes on starting
# containers, possibly ending on a success status.
# shellcheck disable=SC2329
on_signal() {
    cleanup_containers
    exit "$1"
}
trap cleanup_containers EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM

docker run --rm --name "${CONTAINER_PREFIX}setup" --entrypoint bash \
    -e PIP_INDEX="$PIP_INDEX" \
    -v "$QA_SRC:/qa-src:ro" -v "$WORK:/work" \
    "$IMAGE" -lc '
    set -eu
    if [ -z "${NVIDIA_TRITON_SERVER_VERSION:-}" ]; then
        echo "ERROR: NVIDIA_TRITON_SERVER_VERSION is not set in the image" >&2
        exit 90
    fi
    if ! python3 -m pip --version > /dev/null 2>&1; then
        echo "ERROR: the image has no pip for python3" >&2
        exit 91
    fi
    echo "$NVIDIA_TRITON_SERVER_VERSION" > /work/repo_version
    python3 -m pip install --quiet --disable-pip-version-check --no-warn-script-location \
        --target /work/pylib --index-url "$PIP_INDEX" \
        "numpy<2" "tritonclient[all]" "onnx==1.22.0" psutil requests
    export PYTHONPATH=/work/pylib:/qa-src/common
    D=/work/data/$NVIDIA_TRITON_SERVER_VERSION
    OPSET=26
    gen() { echo "=== $*"; python3 "$@"; }
    gen /qa-src/common/gen_qa_models.py --onnx --onnx_opset=$OPSET --models_dir=$D/qa_model_repository
    gen /qa-src/common/gen_qa_models.py --onnx --onnx_opset=$OPSET --variable --models_dir=$D/qa_variable_model_repository
    gen /qa-src/common/gen_qa_identity_models.py --onnx --onnx_opset=$OPSET --models_dir=$D/qa_identity_model_repository
    gen /qa-src/common/gen_qa_reshape_models.py --onnx --onnx_opset=$OPSET --variable --models_dir=$D/qa_reshape_model_repository
    gen /qa-src/common/gen_qa_ort_scalar_models.py --onnx_opset=$OPSET --models_dir=$D/qa_scalar_models
    E=$D/qa_ensemble_model_repository
    gen /qa-src/common/gen_qa_models.py --ensemble --models_dir=$E/qa_model_repository
    gen /qa-src/common/gen_qa_models.py --ensemble --variable --models_dir=$E/qa_variable_model_repository
    gen /qa-src/common/gen_qa_reshape_models.py --ensemble --models_dir=$E/qa_reshape_model_repository
    gen /qa-src/common/gen_qa_identity_models.py --ensemble --models_dir=$E/qa_identity_model_repository
    gen /qa-src/common/gen_qa_sequence_models.py --ensemble --models_dir=$E/qa_sequence_model_repository
    gen /qa-src/common/gen_qa_sequence_models.py --ensemble --variable --models_dir=$E/qa_variable_sequence_model_repository
    python3 - "$D" "${D}_iopoolon" <<EOF
import os, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
shutil.rmtree(dst, ignore_errors=True)
shutil.copytree(src, dst)
line = "parameters: { key: \"io_pooling\" value: { string_value: \"true\" } }\n"
for root, _, files in os.walk(dst):
    if "config.pbtxt" in files:
        path = os.path.join(root, "config.pbtxt")
        text = open(path).read()
        open(path, "w").write(text + ("" if text.endswith("\n") else "\n") + line)
EOF
    chmod -R a+rwX /work' &
wait $! || exit $?
REPO_VERSION=$(cat "$WORK/repo_version")

xml_escape() { sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' -e 's/"/\&quot;/g'; }

# --- Tests, one container each. ---
cases=""
failures=0
skipped=0
count=0
while read -r line; do
    line=${line%%#*}
    [ -z "${line// /}" ] && continue
    read -r -a fields <<< "$line"
    dir=${fields[0]}
    tag=""
    mem=6g
    exports="$CPU_ONLY_EXPORT"
    for kv in "${fields[@]:1}"; do
        case "$kv" in
            QA_TAG=*) tag=${kv#QA_TAG=} ;;
            QA_MEM=*) mem=${kv#QA_MEM=} ;;
        esac
        exports+=" export $(printf '%q' "$kv");"
    done
    name=$dir${tag:+.$tag}
    if [ ! -d "$QA_SRC/$dir" ]; then
        echo "=== $name: $dir is not in this qa tree, skipped"
        skipped=$((skipped + 1))
        count=$((count + 1))
        cases+="  <testcase classname=\"triton-qa\" name=\"$name\" time=\"0\"><skipped message=\"$dir is not in this qa tree\"/></testcase>"$'\n'
        continue
    fi
    res=$RESULTS/$name
    rm -rf "$res" && mkdir -p "$res"
    echo "=== $name ($line)"
    start=$(date +%s)
    timeout $((TEST_TIMEOUT + 300)) docker run --rm --name "${CONTAINER_PREFIX}${name}" "${GPU_ARGS[@]}" \
        --shm-size=1g --memory="$mem" --memory-swap="$mem" --entrypoint bash \
        -v "$QA_SRC:/qa-src:ro" -v "$WORK/data:/data/inferenceserver:ro" -v "$WORK/pylib:/pylib:ro" \
        -v "$HERE/hooks:/prep:ro" -v "$res:/results" \
        -e PYTHONPATH=/pylib -e TEST_TIMEOUT="$TEST_TIMEOUT" -e T="$dir" -e REPO_VERSION="$REPO_VERSION" \
        "$IMAGE" -lc '
        cp -a /qa-src /opt/tritonserver/qa
        # Some QA scripts call "python" rather than "python3".
        command -v python > /dev/null || ln -s "$(command -v python3)" /usr/local/bin/python
        cd /opt/tritonserver/qa/$T || exit 98
        export PATH=$PATH:/pylib/bin
        '"$exports"'
        [ -f /prep/$T.sh ] && . /prep/$T.sh
        timeout $TEST_TIMEOUT bash -x ./test.sh $REPO_VERSION > /results/test.out 2>&1
        rc=$?
        echo $rc > /results/rc
        mkdir -p /results/files
        cp -a *.log *.xml *.txt /results/files/ 2>/dev/null
        exit $rc' > "$res/docker.out" 2>&1 &
    wait $!
    rc=$?
    [ -f "$res/rc" ] || echo "$rc" > "$res/rc"
    secs=$(( $(date +%s) - start ))
    count=$((count + 1))
    echo "    rc=$rc in ${secs}s"
    cases+="  <testcase classname=\"triton-qa\" name=\"$name\" time=\"$secs\">"
    if [ "$rc" != 0 ]; then
        failures=$((failures + 1))
        detail=$(tail -n 60 "$res/test.out" 2>/dev/null | xml_escape)
        cases+="<failure message=\"rc=$rc\">$detail</failure>"
    fi
    cases+="</testcase>"$'\n'
done < "$LIST"

# The report is the only channel through which failures reach Jenkins (junit allowEmptyResults: true), so a report
# that cannot be written must fail the run rather than produce a green build with no results.
JUNIT_TMP=$RESULTS/junit.xml.tmp
if ! {
    echo '<?xml version="1.0" encoding="UTF-8"?>'
    echo "<testsuite name=\"triton-qa\" tests=\"$count\" failures=\"$failures\" skipped=\"$skipped\">"
    printf '%s' "$cases"
    echo '</testsuite>'
} > "$JUNIT_TMP"; then
    echo "ERROR: could not write $JUNIT_TMP (disk full?)" >&2
    exit 1
fi
if [ ! -s "$JUNIT_TMP" ]; then
    echo "ERROR: $JUNIT_TMP is empty" >&2
    exit 1
fi
mv "$JUNIT_TMP" "$RESULTS/junit.xml" || { echo "ERROR: could not write $RESULTS/junit.xml" >&2; exit 1; }
echo "=== $count tests, $failures failed, $skipped skipped"
exit 0

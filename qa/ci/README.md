<!--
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
-->
# qa/ci: running a subset of the L0 tests in CI

`run.sh` runs the `qa/L0_*` tests named in a list against a Triton image, one container per test, and writes a JUnit
report. Upstream's `qa/common/run_all_tests.sh` has no test selection and no report, so this driver sits beside it.
The Jenkins job `thirdparty-triton-qa` only checks out this tree and calls it.

    IMAGE=<registry/name:tag> WORK=<dir> [LIST=qa/ci/cpu.txt] [QA_GPU=0] [TEST_TIMEOUT=3600] qa/ci/run.sh

- **Lists** (`cpu.txt`): one `<L0_dir> [VAR=value ...]` per line. `QA_TAG` names the result, `QA_MEM` caps the container
  memory, `TEST_REPO_ARCH=iopoolon` runs on models with `io_pooling=true`. A directory missing from the tree is
  reported as skipped.
- **Hooks** (`hooks/<L0_dir>.sh`): sourced in the test directory before `test.sh`, on the container's copy of the test.
  They adapt a test to ONNX-only models or to a missing GPU, and say why.
- **Models**: the ONNX models are generated in the image under test with this tree's `common/gen_qa_*.py`. The official
  `common/gen_qa_model_repository.py` was not used: it builds in a separate `ubuntu:22.04` container that needs Docker
  Hub, apt and public PyPI.
- **Results**: `$WORK/results/junit.xml`, and per test `rc`, `test.out`, `files/`.

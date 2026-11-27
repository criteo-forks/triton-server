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
# L0_backend_onnxruntime adaptation for CPU-only runs (sourced in the test dir; edits the container copy of test.sh).
# ORT's CPU execution provider has no bfloat16 Add kernel, so without a GPU the upstream bf16 part cannot load
# onnx_bf16_bf16_bf16 and the script exits before the io_pooling section. Drop that block and keep the rest.
if [ "${TRITON_SERVER_CPU_ONLY:-0}" = 1 ]; then
  python3 - <<'EOF'
s = open("test.sh").read()
start = s.find("# BFLOAT16 test")
end = s.find("wait $SERVER_PID\n", start)
if start < 0 or end < 0:
    print("PREP-WARNING: bf16 block not found in test.sh, left as is")
else:
    end += len("wait $SERVER_PID\n")
    open("test.sh", "w").write(s[:start] + s[end:])
    print("PREP: bf16 block removed (no GPU)")
EOF
fi

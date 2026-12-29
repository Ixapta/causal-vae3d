import json
from pathlib import Path

import pytest

from benchmarks import probe_fix01_cuda_v3_abi as probe

ROOT = Path(__file__).resolve().parents[1]
GATE = 'if(_ixapta_default_arches AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")'
ROUND = "__bfloat162float(__float2bfloat16_rn(v))"


def copy_sources(target, changed=None, old="", new=""):
    """Write new files rather than copy them, as the checkout may be read-only."""
    for name in (probe.KERNELS, probe.TORCH_EXT, probe.CMAKE, "native/v3/ixapta_vae3d_v3_abi.h"):
        text = (ROOT / name).read_text("utf-8")
        if name == changed:
            assert old in text
            text = text.replace(old, new)
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_text(text, "utf-8")
    return target


def test_sources_meet_the_constraints(tmp_path):
    res = probe.probe_cuda_v3_sources(ROOT)
    assert res["problems"] == ()
    assert res["ok"] is True
    witness = tmp_path / "witness.json"
    witness.write_text(json.dumps(res, sort_keys=True), "utf-8")
    again = probe.probe_cuda_v3_sources(copy_sources(tmp_path / "copy"))
    assert witness.read_text("utf-8") == json.dumps(again, sort_keys=True)


@pytest.mark.parametrize(
    "name,old,new,problem",
    [
        (probe.KERNELS, ROUND, "float(__nv_bfloat16(v))", "rn_bf16 does not round"),
        (probe.KERNELS, ROUND, "float(__nv_bfloat16(v))", "1 implicit __nv_bfloat16 conversions remain"),
        (probe.KERNELS, "*f = __bfloat162float(e)", "*f = float(e)", "Elem<__nv_bfloat16> is not specialized"),
        (probe.KERNELS, "return __float2bfloat16_rn(*f)", "return *f", "Elem<__nv_bfloat16> is not specialized"),
        (probe.TORCH_EXT, "int dst_t0, ", "", "does not take the crop and the destination offsets"),
        (probe.TORCH_EXT, 'py::arg("dst_t0") = 0, ', "", "lacks the py::arg defaults"),
        (probe.TORCH_EXT, 'py::arg("out_h") = -1', 'py::arg("out_h") = 0', "lacks the py::arg defaults"),
        (probe.TORCH_EXT, "dW, dst_t0, dst_y0, dst_x0}", "dW, 0, 0, 0}", "does not pass the offsets"),
        (probe.TORCH_EXT, "sH, sW, y0, x0}", "sH, sW, y0, 0}", "does not fill the whole Strip"),
        (probe.TORCH_EXT, " && out.size(0) == 1", "", "does not check the batch size"),
        (probe.TORCH_EXT, "out.dim() == 5 ? out.squeeze(0) : out", "out", "does not take 5D and 4D output"),
        (probe.TORCH_EXT, '"causal_pack_crop"', '"pack_crop"', "exports are"),
        (probe.CMAKE, "86 89 90)", "86 89 90 120)", "before project() are not 86 89 90"),
        (probe.CMAKE, GATE, "if(TRUE)", "from CUDA 12.8 on"),
        (probe.CMAKE, GATE, f"# {GATE}\nif(_ixapta_default_arches)", "from CUDA 12.8 on"),
    ],
)
def test_source_probe_fails_closed(tmp_path, name, old, new, problem):
    res = probe.probe_cuda_v3_sources(copy_sources(tmp_path, name, old, new))
    assert res["ok"] is False
    assert any(problem in found for found in res["problems"]), res["problems"]


def test_kernels_compile_under_pytorch_macros(tmp_path):
    res = probe.audit_v3_bf16_compile(ROOT, tmp_path / "ptx")
    if res["status"] == "TOOLCHAIN_ABSENT":
        assert res["returncode"] is None
        return
    assert (res["status"], res["returncode"], res["problems"]) == ("PASSED", 0, ()), res["stderr_tail"]
    old = copy_sources(tmp_path / "old", probe.KERNELS, ROUND, "float(__nv_bfloat16(v))")
    res = probe.audit_v3_bf16_compile(old, tmp_path / "old_ptx")
    assert res["status"] == "FAILED"
    assert res["returncode"] != 0


def test_missing_toolchain_is_reported(tmp_path):
    res = probe.audit_v3_bf16_compile(ROOT, tmp_path / "ptx", toolchain=tmp_path)
    assert res == {"status": "TOOLCHAIN_ABSENT", "returncode": None, "problems": ("nvcc not found",)}
    assert not (tmp_path / "ptx").exists()

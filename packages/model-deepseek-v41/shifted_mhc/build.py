import base64
import json
import os
import sys
import sysconfig
from hashlib import sha256
from http import HTTPStatus
from http.client import HTTPSConnection
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

REVISION = "08c86d27333cce0d8ac73c587e562394bf1ae0be"
SOURCES = {
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "vllm/cute_utils/cvt.py": "dce52c43868475dbf02d572cd8675f359ad6baaa992fa99d48d6751dda927dd2",
    "vllm/models/deepseek_v41/nvidia/ops/mhc_boundary.py": (
        "42ab24c32182ea0f218ba0eddb67c0c513f05c5dac3597a8c7a8a27a0dae807a"
    ),
}


def load_source(path: str, digest: str) -> bytes:
    local = os.environ.get("SGLANG_VLLM_SHIFTED_MHC_DIR")
    if local:
        data = (Path(local) / Path(path).name).read_bytes()
    else:
        connection = HTTPSConnection("api.github.com", timeout=30)
        try:
            connection.request(
                "GET",
                f"/repos/vllm-project/vllm/contents/{path}?ref={REVISION}",
                headers={"User-Agent": "sglang.cpp", "Accept": "application/json"},
            )
            response = connection.getresponse()
            if response.status != HTTPStatus.OK:
                raise OSError(f"GitHub source request failed for {path}: {response.status}")
            data = base64.b64decode(json.load(response)["content"])
        finally:
            connection.close()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected vLLM {REVISION} source digest for {path}")
    return data


def load_boundary(root: Path, sources: dict[str, bytes]) -> ModuleType:
    (root / "cvt.py").write_bytes(sources["cvt.py"])
    source = sources["mhc_boundary.py"].decode()
    substitutions = {
        "import torch\n": "",
        "from vllm.cute_utils.cvt import": "from cvt import",
        "make_fake_stream(use_tvm_ffi_env_stream=True)": "make_fake_stream()",
        "--opt-level 2 --enable-tvm-ffi": "--opt-level 2 --keep-cubin",
    }
    for before, after in substitutions.items():
        if source.count(before) != 1:
            raise ValueError(f"Unexpected source anchor {before!r}")
        source = source.replace(before, after)
    (root / "mhc_boundary.py").write_text("from __future__ import annotations\n" + source)
    dsl = Path(sysconfig.get_path("purelib")) / "nvidia_cutlass_dsl" / "dsl_packages"
    sys.path[:0] = [str(root), str(dsl)]
    return import_module("mhc_boundary")


def write_images(output: Path, boundary: ModuleType) -> dict[str, str]:
    table = []
    manifest = {}
    compile_tile = vars(boundary)["_compile"]
    with output.open("w", encoding="utf-8") as source:
        print('#include "sglang/model_deepseek_v41/detail/shifted_mhc_images.h"\n', file=source)
        print("namespace sglang::deepseek_v41 {\nnamespace {\n", file=source)
        for tile in boundary.TILES:
            kernel = compile_tile(5120, 20, tile)
            image = kernel.artifacts.CUBIN
            shared = boundary.MhcBoundaryKernel(5120, 20, tile).smem_bytes
            table.append(f"    {{shifted_mhc_tile_{tile}, {shared}}},")
            manifest[str(tile)] = sha256(image).hexdigest()
            print(
                f"alignas(16) constexpr unsigned char shifted_mhc_tile_{tile}[] = {{", file=source
            )
            for start in range(0, len(image), 16):
                print(
                    "    " + " ".join(f"0x{byte:02x}," for byte in image[start : start + 16]),
                    file=source,
                )
            print("};\n", file=source)
        print(
            "constexpr ShiftedMhcImage images[] = {",
            *table,
            "};\n\n}",
            "\nconst ShiftedMhcImage& shifted_mhc_image(size_t index) noexcept {",
            "    return images[index];",
            "}\n\n}",
            sep="\n",
            file=source,
        )
    return manifest


def identify_tool(tool: Path) -> dict[str, str]:
    return {"path": str(tool), "sha256": sha256(tool.read_bytes()).hexdigest()}


def main(output: Path, compiler: Path, uv: Path) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUTE_DSL_ARCH"] = "sm_100a"
    sources = {Path(path).name: load_source(path, digest) for path, digest in SOURCES.items()}
    with TemporaryDirectory(dir=output, prefix="compile-") as folder:
        root = Path(folder)
        os.environ["CUTE_DSL_DUMP_DIR"] = str(root)
        boundary = load_boundary(root, sources)
        source = root / "shifted_mhc_images.cpp"
        manifest = write_images(source, boundary)
        receipt = {
            "vllm_revision": REVISION,
            "source_sha256": SOURCES,
            "cubin_sha256": manifest,
            "tools": {
                "uv": identify_tool(uv),
                "c++": identify_tool(compiler),
                "python": identify_tool(Path(sys.executable).resolve()),
            },
        }
        receipt_path = root / "shifted_mhc.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        license_path = root / "vLLM.LICENSE"
        license_path.write_bytes(sources["LICENSE"])
        for artifact in (source, receipt_path, license_path):
            artifact.replace(output / artifact.name)


if __name__ == "__main__":
    directory, cxx, uv_executable = map(Path, sys.argv[1:])
    main(directory.resolve(), cxx, uv_executable)

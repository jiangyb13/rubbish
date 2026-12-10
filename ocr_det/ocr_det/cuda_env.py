import glob
import os
import site
import sys


def ensure_cuda_libs():
    """让 torch/paddle 共用 pip 里的 CUDA 12.x 库，避免用到系统旧版 libcudart。

    系统 LD_LIBRARY_PATH 里 /usr/local/cuda 可能是 12.1，而 torch 2.10 需要
    CUDA 12.8 的 libcudart。这里把 site-packages/nvidia/*/lib 放到最前面，
    然后重新 exec 当前脚本，使动态链接器按新路径加载库。
    """
    if os.environ.get("_OCR_CUDA_LIBS_SET") == "1":
        return

    roots = set(site.getsitepackages())
    try:
        roots.add(site.getusersitepackages())
    except Exception:
        pass

    libs = []
    for root in roots:
        libs.extend(glob.glob(os.path.join(root, "nvidia", "*", "lib")))
    libs = sorted({d for d in libs if os.path.isdir(d)})
    if not libs:
        return

    old = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = ":".join(libs + ([old] if old else []))
    os.environ["_OCR_CUDA_LIBS_SET"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)

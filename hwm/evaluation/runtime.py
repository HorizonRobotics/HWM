from contextlib import ExitStack, contextmanager
import ctypes
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


def devices():
    import torch
    from mujoco.egl import egl_ext as egl
    from OpenGL.EGL.NV.device_cuda import EGL_CUDA_DEVICE_NV

    count = torch.cuda.device_count()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = visible.split(",") if visible is not None else list(map(str, range(count)))
    if not count or len(ids) != count or len(set(ids)) != count:
        raise RuntimeError("Expected one or more distinct visible CUDA devices")

    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int,
                             ctypes.POINTER(ctypes.c_ssize_t))(egl.eglGetProcAddress("eglQueryDeviceAttribEXT"))
    render = {}
    for index, device in enumerate(egl.eglQueryDevicesEXT()):
        ordinal = ctypes.c_ssize_t()
        if query(device, EGL_CUDA_DEVICE_NV, ctypes.byref(ordinal)):
            render[ordinal.value] = index
    if any(i not in render for i in range(count)):
        raise RuntimeError("A visible CUDA device has no matching NVIDIA EGL device")
    return [(gpu, render[i]) for i, gpu in enumerate(ids)]


def bind_client(gpu, egl):
    if gpu is not None:
        os.environ.update(CUDA_VISIBLE_DEVICES="", MUJOCO_EGL_DEVICE_ID=str(egl))


@contextmanager
def local_servers(output, job_count):
    from .weights import prepare_weights

    pairs = devices()[:job_count]
    prepare_weights(os.environ["CHECKPOINT"], os.environ["ASSETS"])
    deadline = time.monotonic() + int(os.environ.get("READY_TIMEOUT", 1200))
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        starting = []
        for gpu, egl in pairs:
            port = Path(tmp) / f"port-{egl}"
            log = output / ("policy.log" if len(pairs) == 1 else f"policy-gpu-{gpu}.log")
            stream = stack.enter_context(log.open("w"))
            proc = stack.enter_context(subprocess.Popen(
                [sys.executable, "-P", "-u", "-m", "hwm.policy.serve",
                 "--checkpoint", os.environ["CHECKPOINT"], "--assets", os.environ["ASSETS"],
                 "--port", "0", "--ready-file", str(port)],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "HF_HUB_OFFLINE": "1"}, stdout=stream, stderr=subprocess.STDOUT))
            stack.callback(proc.terminate)
            starting.append((gpu, egl, proc, port, log))

        for _, _, proc, port, log in starting:
            while not port.is_file() or not port.stat().st_size:
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"Policy did not become ready; see {log}")
                time.sleep(0.5)
        yield [(gpu, egl, f"http://127.0.0.1:{port.read_text().strip()}") for gpu, egl, _, port, _ in starting]

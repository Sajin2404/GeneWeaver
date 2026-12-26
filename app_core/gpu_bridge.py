from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple

_COLAB_URL: str = os.getenv("COLAB_GPU_URL", "").strip().rstrip("/")


def get_colab_url() -> str:
    return _COLAB_URL


def set_colab_url(url: str) -> str:
    global _COLAB_URL
    _COLAB_URL = (url or "").strip().rstrip("/")
    return _COLAB_URL


def detect_local_cuda() -> Tuple[bool, Optional[str]]:
    try:
        from numba import cuda

        if cuda.is_available():
            dev = cuda.get_current_device()
            name = dev.name.decode("utf-8", errors="ignore") if isinstance(dev.name, bytes) else str(dev.name)
            return True, name
    except Exception:
        pass
    return False, None


def probe_colab(url: Optional[str] = None, timeout: float = 3.0) -> Dict[str, Any]:
    target = (url if url is not None else _COLAB_URL).strip().rstrip("/")
    if not target:
        return {"connected": False, "url": "", "cuda_available": False, "reason": "No Colab GPU URL configured"}
    try:
        req = urllib.request.Request(f"{target}/api/health", headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            ok = resp.status == 200 and data.get("status") == "ok"
            return {
                "connected": ok,
                "url": target,
                "cuda_available": bool(data.get("cuda_available", False)),
                "reason": None if ok else "Unhealthy Colab response",
            }
    except Exception as exc:
        return {"connected": False, "url": target, "cuda_available": False, "reason": str(exc)}


def forward_multipart(
    endpoint_path: str,
    fields: Dict[str, str],
    file_tuple: Optional[Tuple[str, bytes, str]],
    timeout: float = 180.0,
) -> Optional[Dict[str, Any]]:
    target = _COLAB_URL
    if not target:
        return None
    boundary = "----GeneWeaverColabBoundary7MA4YWxkTrZu0gW"
    body = bytearray()
    for k, v in fields.items():
        body.extend(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    if file_tuple is not None:
        filename, content, mime = file_tuple
        body.extend(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"fasta_file\"; filename=\"{filename}\"\r\nContent-Type: {mime}\r\n\r\n".encode("utf-8")
        )
        body.extend(content)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode("utf-8"))
    req = urllib.request.Request(
        f"{target}{endpoint_path}",
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None

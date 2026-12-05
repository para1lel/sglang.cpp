import sys
from ctypes import CDLL, Structure, byref, c_uint, c_ulonglong, c_void_p, sizeof

MAX_IDLE_BYTES = 4 * 1024 * 1024
NVML_ERROR_INSUFFICIENT_SIZE = 7


class Memory(Structure):
    _fields_ = [
        ("version", c_uint),
        ("total", c_ulonglong),
        ("reserved", c_ulonglong),
        ("free", c_ulonglong),
        ("used", c_ulonglong),
    ]


class Utilization(Structure):
    _fields_ = [("gpu", c_uint), ("memory", c_uint)]


def require(condition: object, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def check(nvml: CDLL, query: str, *args: object) -> None:
    status = getattr(nvml, query)(*args)
    require(status == 0, f"{query} failed with NVML status {status}")


def require_idle(nvml: CDLL, uuid: str) -> tuple[int, int]:
    device = c_void_p()
    check(nvml, "nvmlDeviceGetHandleByUUID", uuid.encode(), byref(device))
    active, pending = c_uint(), c_uint()
    check(nvml, "nvmlDeviceGetMigMode", device, byref(active), byref(pending))
    require(not (active.value or pending.value), "MIG is enabled or pending")

    for owner in ("Compute", "Graphics", "MPSCompute"):
        query = f"nvmlDeviceGet{owner}RunningProcesses_v3"
        count = c_uint()
        status = getattr(nvml, query)(device, byref(count), None)
        if status in (0, NVML_ERROR_INSUFFICIENT_SIZE):
            require(count.value == 0, f"{owner} processes present ({count.value})")
        require(status == 0, f"{query} failed with NVML status {status}")

    utilization = Utilization()
    check(nvml, "nvmlDeviceGetUtilizationRates", device, byref(utilization))
    require(not (utilization.gpu or utilization.memory), "GPU or memory utilization is nonzero")

    nvml_memory_v2 = sizeof(Memory) | (2 << 24)
    memory = Memory(version=nvml_memory_v2)
    check(nvml, "nvmlDeviceGetMemoryInfo_v2", device, byref(memory))
    require(
        memory.total > 0 and memory.total == memory.reserved + memory.free + memory.used,
        "GPU memory accounting is inconsistent",
    )
    require(memory.used <= MAX_IDLE_BYTES, f"GPU has {memory.used} allocated bytes (limit 4 MiB)")
    return memory.used, memory.reserved


def main(uuids: list[str]) -> None:
    nvml = CDLL("libnvidia-ml.so.1")
    check(nvml, "nvmlInit_v2")
    admissions = {}
    try:
        for uuid in uuids:
            admissions[uuid] = require_idle(nvml, uuid)
    except (AttributeError, RuntimeError) as error:
        message = f"{uuid}: {error}"
        raise RuntimeError(message) from error
    finally:
        nvml.nvmlShutdown()
    for uuid, (used, reserved) in admissions.items():
        print(f"gpu_idle_admission={uuid} used_bytes={used} driver_reserved_bytes={reserved}")


if __name__ == "__main__":
    devices = sys.argv[1:]
    if not devices:
        raise SystemExit("Pass at least one GPU UUID to check.")
    try:
        main(devices)
    except (AttributeError, OSError, RuntimeError) as error:
        raise SystemExit(f"GPU idle check failed: {error}") from None

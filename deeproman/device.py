import os, subprocess
import torch


def get_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _read_int(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):  # missing, or "max"
        return None


def _cgroup_free():
    """Memory left inside a container limit (bytes), or None. /proc/meminfo shows the whole host."""
    for limit, used, stat, key in (
            ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current",
             "/sys/fs/cgroup/memory.stat", "inactive_file"),
            ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes",
             "/sys/fs/cgroup/memory/memory.stat", "total_inactive_file")):
        lim, use = _read_int(limit), _read_int(used)
        if lim is None or use is None or lim >= 1 << 60:
            continue
        try:  # file cache counts as "used" but is given back on demand
            with open(stat) as f:
                use -= int(dict(line.split() for line in f).get(key, 0))
        except (OSError, ValueError):
            pass
        return max(lim - use, 0)
    return None


def host_free_bytes():
    """RAM this process can still use: min of the machine's available memory and any container limit."""
    free = None
    try:
        import psutil
        free = psutil.virtual_memory().available
    except ImportError:
        try:
            with open("/proc/meminfo") as f:
                free = next(int(l.split()[1]) * 1024 for l in f if l.startswith("MemAvailable"))
        except (OSError, StopIteration):
            try:  # macOS without psutil
                out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines()
                page = int(out[0].split("page size of")[1].split()[0])
                free = page * sum(int(l.split()[-1].rstrip(".")) for l in out
                                  if l.startswith(("Pages free", "Pages inactive", "Pages speculative")))
            except (OSError, IndexError, ValueError):
                free = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2
    cg = _cgroup_free()
    return int(free if cg is None else min(free, cg))


def free_bytes(dev):
    """Memory currently available for tensors on `dev` (GPU memory for cuda, RAM for cpu)."""
    if dev.type == "cuda":
        torch.cuda.empty_cache()  # hand back what earlier steps left cached
        return int(torch.cuda.mem_get_info(dev)[0])
    if dev.type == "mps":  # unified memory: bounded by both the GPU working-set limit and free RAM
        torch.mps.empty_cache()
        room = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
        return int(max(0, min(room, host_free_bytes())))
    return host_free_bytes()

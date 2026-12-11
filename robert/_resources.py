"""CPU allocation detection independent of numerical-library thread limits."""
from numbers import Integral
import os
from pathlib import Path
import sys


def _read(path):
    try:
        return Path(path).read_text(encoding='ascii').strip()
    except (OSError, UnicodeError):
        return ''


def _affinity_count():
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        # psutil is an existing ROBERT dependency and also covers Windows on
        # Python 3.12, where os.process_cpu_count is not yet available.
        try:
            import psutil
            return len(psutil.Process().cpu_affinity())
        except (ImportError, AttributeError, NotImplementedError, OSError):
            return None
        except psutil.Error:
            return None


def _cgroup_limits():
    """Read both unified/v1 quotas, including stricter parent cgroups."""
    if not sys.platform.startswith('linux'):
        return []
    memberships = []
    for line in _read('/proc/self/cgroup').splitlines():
        fields = line.split(':', 2)
        if len(fields) == 3:
            memberships.append((fields[1].split(','), fields[2]))
    roots = [(Path('/sys/fs/cgroup'), '', True),
             (Path('/sys/fs/cgroup/cpu'), 'cpu', False),
             (Path('/sys/fs/cgroup/cpu,cpuacct'), 'cpu', False)]
    limits, seen = [], set()
    for root, controller, unified in roots:
        candidates = [root]
        for controllers, relative in memberships:
            if controller not in controllers:
                continue
            current = root / relative.lstrip('/')
            if '..' in current.parts:
                continue
            while current != root and current.is_relative_to(root):
                candidates.append(current)
                current = current.parent
        for directory in candidates:
            if directory in seen:
                continue
            seen.add(directory)
            try:
                if unified:
                    quota, period = _read(directory / 'cpu.max').split()
                else:
                    quota = _read(directory / 'cpu.cfs_quota_us')
                    period = _read(directory / 'cpu.cfs_period_us')
                quota, period = int(quota), int(period)
                if quota > 0 and period > 0:
                    # Do not round a fractional allocation up to another worker.
                    limits.append(max(1, quota // period))
            except ValueError:
                pass  # unlimited ("max"/-1), absent, or unreadable quota
    return limits


def available_cpus():
    """Return usable CPU capacity, not current idle CPUs or the host's size."""
    process_count = getattr(os, 'process_cpu_count', lambda: None)()
    counts = [os.cpu_count(), process_count, _affinity_count(), *_cgroup_limits()]
    for name in ('SLURM_CPUS_PER_TASK',):
        try:
            counts.append(int(os.environ[name]))
        except (KeyError, ValueError):
            pass
    return min((int(count) for count in counts if isinstance(count, Integral) and count > 0), default=1)

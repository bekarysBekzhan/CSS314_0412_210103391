import os, sys, time, json, math, hashlib, platform, statistics
import multiprocessing as mp
from array import array
from concurrent.futures import ProcessPoolExecutor
try:
    import resource
except ImportError:
    resource = None

PS = [1, 2, 4, 8]
TRIALS = 2
SWEEPS = 40
TARGET_T1 = 150.0
CAL = "logs/calibration_task2.json"
LOG = "logs/task2.jsonl"
M64 = (1 << 64) - 1
LCG_A, LCG_C = 6364136223846793005, 1442695040888963407
MIX = 0x9E3779B97F4A7C15
BARRIER = None

def init_worker(barrier):
    global BARRIER
    BARRIER = barrier

def rusage(who="SELF"):
    if resource is None:
        return {"utime": time.process_time(), "stime": None, "maxrss_kb": None,
                "nvcsw": None, "nivcsw": None}
    r = resource.getrusage(resource.RUSAGE_SELF if who == "SELF" else resource.RUSAGE_CHILDREN)
    return {"utime": r.ru_utime, "stime": r.ru_stime, "maxrss_kb": r.ru_maxrss,
            "nvcsw": r.ru_nvcsw, "nivcsw": r.ru_nivcsw}

def noop(_):
    time.sleep(0.2)               # forces all p workers to spawn
    return os.getpid()

def sweep(buf, m, state, sweeps):
    """Pseudo-random-stride read-modify-write passes. Stride is coprime to m,
    so each sweep touches every element exactly once, in cache-hostile order."""
    for _ in range(sweeps):
        state = (state * LCG_A + LCG_C) & M64
        stride = m // 7 + (state >> 11) % (m // 2)
        while math.gcd(stride, m) != 1:
            stride += 1
        i = state % m
        for _ in range(m):
            v = buf[i]
            buf[i] = (v * MIX + i + 1) & M64
            i += stride
            if i >= m:
                i -= m
    return state

def worker_state(wid):
    h = hashlib.sha256(f"gustafson-task2:{wid}".encode()).digest()
    return int.from_bytes(h[:8], "little")

def kernel(args):
    wid, m1, sweeps = args
    t_a = time.perf_counter_ns()
    buf = array("Q", [0]) * m1                      # private buffer, pages touched
    t_b = time.perf_counter_ns()
    BARRIER.wait(timeout=600)                       # all workers start sweeping together
    t_c = time.perf_counter_ns()
    sweep(buf, m1, worker_state(wid), sweeps)
    t_d = time.perf_counter_ns()
    digest = hashlib.sha256(buf).hexdigest()
    t_e = time.perf_counter_ns()
    return {"pid": os.getpid(), "worker_id": wid, "m1": m1, "sweeps": sweeps,
            "t_alloc_s": (t_b - t_a) / 1e9, "t_sweep_s": (t_d - t_c) / 1e9,
            "t_hash_s": (t_e - t_d) / 1e9, "sha256": digest,
            "bytes": 8 * m1, **rusage()}

def run_trial(p, m1):
    barrier = mp.Barrier(p)
    a = time.perf_counter_ns()
    with ProcessPoolExecutor(max_workers=p, initializer=init_worker,
                             initargs=(barrier,)) as ex:
        pids = set(ex.map(noop, range(p)))
        if len(pids) != p:
            raise RuntimeError(f"expected {p} workers, got {len(pids)}")
        b = time.perf_counter_ns()                  # setup done
        res = list(ex.map(kernel, [(w, m1, SWEEPS) for w in range(p)]))
        c = time.perf_counter_ns()                  # parallel done
        res.sort(key=lambda r: r["worker_id"])
        final = hashlib.sha256("".join(r["sha256"] for r in res).encode()).hexdigest()
        d = time.perf_counter_ns()                  # reduce done
    e = time.perf_counter_ns()
    Ts, Tpar, Tred, Tp = (b - a) / 1e9, (c - b) / 1e9, (d - c) / 1e9, (e - a) / 1e9
    return {"p": p, "m1": m1, "W_ratio": p, "total_bytes": 8 * m1 * p,
            "parent_pid": os.getpid(), "worker_pids": sorted(pids),
            "Tsetup": Ts, "Tparallel": Tpar, "Treduce": Tred, "Tp": Tp,
            "alpha_p": (Ts + Tred) / Tp,
            "Tsweep_max": max(r["t_sweep_s"] for r in res),
            "Tsweep_mean": statistics.mean(r["t_sweep_s"] for r in res),
            "peak_rss_kb_max": max((r["maxrss_kb"] or 0) for r in res),
            "sha256": final, "workers": res,
            "parent_rusage": rusage(), "children_rusage": rusage("CHILDREN"),
            "platform": platform.platform(), "cpu_count": os.cpu_count()}

def timed_sweeps(m, sweeps):
    buf = array("Q", [0]) * m
    t = time.perf_counter()
    sweep(buf, m, worker_state(0), sweeps)
    return time.perf_counter() - t

def calibrate():
    probe = 8_000_000                                # 64 MB: well past L2 and typical L3
    per_elem = timed_sweeps(probe, 1) / probe
    m1 = int(TARGET_T1 / (SWEEPS * per_elem))
    per_elem = timed_sweeps(m1, 2) / (2 * m1)        # re-measure at the real size
    m1 = int(TARGET_T1 / (SWEEPS * per_elem))
    pred = SWEEPS * m1 * per_elem
    os.makedirs("logs", exist_ok=True)
    json.dump({"M1": m1, "predicted_T1": pred, "per_elem_ns": per_elem * 1e9}, open(CAL, "w"))
    print(f"M1={m1:,} elements ({8*m1/2**20:.0f} MiB/worker, "
          f"{8*m1*8/2**30:.2f} GiB at p=8), predicted T1={pred:.0f}s")

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        return calibrate()
    m1 = json.load(open(CAL))["M1"]
    t1_tp, t1_sw = [], []
    for p in PS:
        for trial in range(1, TRIALS + 1):
            rec = run_trial(p, m1)
            rec["trial"] = trial
            if p == 1:
                t1_tp.append(rec["Tp"]); t1_sw.append(rec["Tsweep_max"])
            rec["E_weak"] = statistics.mean(t1_tp) / rec["Tp"]
            rec["E_weak_sweep"] = statistics.mean(t1_sw) / rec["Tsweep_max"]
            rec["S_scaled"] = p - rec["alpha_p"] * (p - 1)
            with open(LOG, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"p={p} trial={trial} Tp={rec['Tp']:.1f}s alpha={rec['alpha_p']:.4f} "
                  f"E_weak={rec['E_weak']:.3f} E_sweep={rec['E_weak_sweep']:.3f} "
                  f"rss={rec['peak_rss_kb_max']/1024:.0f}MiB", flush=True)

if __name__ == "__main__":
    main()
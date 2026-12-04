import os, sys, time, json, math, random, hashlib, getpass, platform, statistics
from concurrent.futures import ProcessPoolExecutor
try:
    import resource
except ImportError:
    resource = None

PS = [1, 2, 4, 8]
TRIALS = 3
CAL = "logs/calibration.json"
LOG = "logs/task1.jsonl"
STEPS = 16

def rusage():
    if resource is None:
        return {"utime": time.process_time(), "stime": None, "maxrss": None,
                "nvcsw": None, "nivcsw": None}
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {"utime": r.ru_utime, "stime": r.ru_stime, "maxrss": r.ru_maxrss,
            "nvcsw": r.ru_nvcsw, "nivcsw": r.ru_nivcsw}

def seed_for(worker_id):
    try:
        user = os.getlogin()
    except OSError:
        user = getpass.getuser()
    node = platform.node()
    return hashlib.sha256(f"{node}:{user}:{worker_id}".encode()).hexdigest()

def noop(_):
    time.sleep(0.05)          # forces distinct workers to spin up
    return os.getpid()

def kernel(args):
    """Path-integral style MC: average exp(-S) over random-walk paths."""
    worker_id, n = args
    t0 = time.perf_counter_ns()
    rng = random.Random(seed_for(worker_id))
    gauss, exp = rng.gauss, math.exp
    dt = 1.0 / STEPS
    acc = 0.0
    for _ in range(n):
        x = s = 0.0
        for _ in range(STEPS):
            x += gauss(0.0, 0.25)
            s += 0.5 * x * x * dt
        acc += exp(-s)
    t1 = time.perf_counter_ns()
    return {"pid": os.getpid(), "worker_id": worker_id, "n": n, "partial": acc,
            "t_ns": t1 - t0, **rusage()}

def run_trial(p, n1):
    a = time.perf_counter_ns()
    with ProcessPoolExecutor(max_workers=p) as ex:
        pids = list(ex.map(noop, range(p)))
        b = time.perf_counter_ns()                       # setup done
        res = list(ex.map(kernel, [(w, n1) for w in range(p)]))
        c = time.perf_counter_ns()                       # parallel done
        total = sum(r["partial"] for r in res)
        estimate = total / (p * n1)
        d = time.perf_counter_ns()                       # reduce done
    e = time.perf_counter_ns()
    digest = hashlib.sha256(repr([r["partial"] for r in res]).encode()).hexdigest()
    Ts, Tpar, Tred = (b - a) / 1e9, (c - b) / 1e9, (d - c) / 1e9
    Tp = (e - a) / 1e9
    return {"p": p, "n1": n1, "W_ratio": p, "parent_pid": os.getpid(),
            "worker_pids": sorted({r["pid"] for r in res}), "Tsetup": Ts,
            "Tparallel": Tpar, "Treduce": Tred, "Tp": Tp,
            "alpha_p": (Ts + Tred) / Tp, "estimate": estimate,
            "sha256": digest, "workers": res, "parent_rusage": rusage()}

def calibrate(target=195.0):
    # 1) short probe (~2-5 s) to estimate cost per sample
    n = 20_000
    while True:
        t = time.perf_counter()
        kernel((0, n))
        dt = time.perf_counter() - t
        if dt >= 2.0:
            break
        n *= 2
    n = int(n * target / dt)
    # 2) one real full-size run in a worker process, then one correction
    t = time.perf_counter()
    with ProcessPoolExecutor(1) as ex:
        ex.submit(kernel, (0, n)).result()
    T1 = time.perf_counter() - t
    n = int(n * target / T1)
    os.makedirs("logs", exist_ok=True)
    json.dump({"N1": n, "last_T1": T1}, open(CAL, "w"))
    print(f"N1={n} (measured T1={T1:.1f}s before correction)")

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        return calibrate()
    n1 = json.load(open(CAL))["N1"]
    t1_times = []
    for p in PS:
        for trial in range(1, TRIALS + 1):
            rec = run_trial(p, n1)
            rec["trial"] = trial
            if p == 1:
                t1_times.append(rec["Tp"])
            T1 = statistics.mean(t1_times)
            rec["E_weak"] = T1 / rec["Tp"]
            rec["S_scaled"] = p - rec["alpha_p"] * (p - 1)
            with open(LOG, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"p={p} trial={trial} Tp={rec['Tp']:.1f}s "
                  f"E={rec['E_weak']:.3f} alpha={rec['alpha_p']:.4f}", flush=True)

if __name__ == "__main__":
    main()
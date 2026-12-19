"""v6 pipeline. python finish_v6.py status | download | gguf | score
download: adapter -> release_v6/adapter_4b ; gguf: merge LoRA (AutoModelForImageTextToText) -> /root/v6_merged -> /root/gguf/kyc-name-match-judge-v6-Q8_0.gguf
score: llama-server on the Q8_0 file -> preds/gguf_v6q8_<set>.jsonl for the gate sets, then copies to release_v6/preds_v6_<set>.jsonl"""
import io, json, pathlib, sys, tarfile, subprocess, time, shutil
ROOT = pathlib.Path(__file__).parent; RUN = json.loads((ROOT / "release_v6/v6_run.json").read_text())
def ad():
    from adaption_client import client; return client
def status():
    r = ad().autoscientist.get(RUN["run_id"]); print(r.status, r.iterations_completed, r.best_win_rate, r.download_available, r.error or ""); return r
def download():
    import zstandard
    c = ad(); r = c.autoscientist.get(RUN["run_id"]); out = ROOT / "release_v6/adapter_4b"
    if not r.download_available: print("not ready", r.status); return False
    raw = c.autoscientist.download(RUN["run_id"], timeout=1800).read()
    data = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read() if raw[:4] == b"\x28\xb5\x2f\xfd" else raw
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for m in t.getmembers():
            if m.isfile() and ".." not in m.name and not m.name.startswith("/"): m.name = pathlib.Path(m.name).name; t.extract(m, out)
    RUN.update(best_win_rate=r.best_win_rate, iterations_completed=r.iterations_completed, status=str(r.status),
               best_hyperparams=str(r.best_hyperparams))
    (ROOT / "release_v6/v6_run.json").write_text(json.dumps(RUN, indent=1)); print("saved", sorted(p.name for p in out.iterdir())); return True
def gguf():
    sh = lambda c: subprocess.run(c, shell=True, check=True, stdout=open("/tmp/v6/gguf_build.log", "a"), stderr=subprocess.STDOUT)
    sh(f"python3 /root/merge_v4.py '{ROOT}/release_v6/adapter_4b' /root/v6_merged")
    sh("python3 /root/llama.cpp/convert_hf_to_gguf.py /root/v6_merged --outtype q8_0 --outfile /root/gguf/kyc-name-match-judge-v6-Q8_0.gguf")
    print("gguf ok")
def score(sets=("akblind", "realspell", "docformat", "ood_india", "cross_script", "test_v1", "test_v2")):
    s = subprocess.Popen("/root/llama.cpp/build/bin/llama-server -m /root/gguf/kyc-name-match-judge-v6-Q8_0.gguf --jinja -c 4096 -np 2 -t 4 --port 8088",
                         shell=True, stdout=open("/tmp/v6/llama_v6.log", "w"), stderr=subprocess.STDOUT)
    import urllib.request
    for _ in range(90):
        try:
            if b"ok" in urllib.request.urlopen("http://localhost:8088/health", timeout=3).read(): break
        except Exception: time.sleep(3)
    try:
        for st in sets:
            subprocess.run(f"python3 eval_gguf.py v6q8 {st}", shell=True, cwd=ROOT, stdout=open("/tmp/v6/score_v6.log", "a"), stderr=subprocess.STDOUT)
            shutil.copy(ROOT / f"preds/gguf_v6q8_{st}.jsonl", ROOT / f"release_v6/preds_v6_{st}.jsonl")
    finally: s.terminate()
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "status": status()
    elif c == "download": download()
    elif c == "gguf": gguf()
    elif c == "score": score(tuple(sys.argv[2:]) or ("akblind", "realspell", "docformat", "ood_india", "cross_script", "test_v1", "test_v2"))
    elif c == "all":
        while not ad().autoscientist.get(RUN["run_id"]).download_available:
            r = ad().autoscientist.get(RUN["run_id"])
            if "fail" in str(r.status).lower(): print("FAILED", r.error); sys.exit(1)
            time.sleep(300)
        download(); gguf(); score(); print("ALL DONE")

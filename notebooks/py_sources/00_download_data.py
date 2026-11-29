# %% [markdown]
# # Notebook 0 — Download NTCIR-19 ToT (English) data once
#
# Run this with **Save Version → Save & Run All (Commit)** (Internet On, Accelerator None) and close the browser.
# It takes about 1 hour (Zenodo ~2 MB/s). The files are saved as this notebook's **output**
# (~8 GB of the 20 GB /kaggle/working limit). Attach that output to Notebook 1 via **Add Input → Your Work → Notebooks**.

# %%
import os, subprocess, time
OUT = "/kaggle/working"
FILES = {
    "corpus-en.jsonl.gz":     ("https://zenodo.org/records/18777084/files/corpus-en.jsonl.gz",     "3229923fdbc4151fc6911085265713f4"),
    "queries-train-en.jsonl": ("https://zenodo.org/records/18777084/files/queries-train-en.jsonl", "f9e3c5e5acbaedb28aa112cef6306c12"),
    "qrels-train-en.txt":     ("https://zenodo.org/records/18777084/files/qrels-train-en.txt",     "bc8c154d45d6e1583d79e20f8305c449"),
    "queries-dev-en.jsonl":   ("https://zenodo.org/records/18777084/files/queries-dev-en.jsonl",   "a1e27e3e85b5521cd4ee76f903f594b1"),
    "qrels-dev-en.txt":       ("https://zenodo.org/records/18777084/files/qrels-dev-en.txt",       "e4cf9ee4e53be21f90f154fc21cbbe20"),
    "queries-test-en.jsonl":  ("https://zenodo.org/records/18482680/files/queries-test-en.jsonl",  "b1a52f75800c17af054d63e7d9f2fa63"),
}
T0 = time.time()
for name, (url, md5) in FILES.items():
    path = f"{OUT}/{name}"
    for attempt in range(5):                       # retry, resuming partial downloads
        rc = subprocess.run(["wget", "-c", "--progress=dot:giga", "-O", path, url]).returncode
        if rc == 0: break
        print(f"wget failed (rc={rc}), retrying in 30 s"); time.sleep(30)
    got = subprocess.run(["md5sum", path], capture_output=True, text=True).stdout.split()[0]
    print(f"{name:26s} {os.path.getsize(path)/1e9:6.2f} GB  md5 {'OK' if got == md5 else 'MISMATCH ' + got}"
          f"  [{(time.time()-T0)/60:.1f} min]", flush=True)
    assert got == md5, f"md5 mismatch for {name}"
print("ALL DONE")

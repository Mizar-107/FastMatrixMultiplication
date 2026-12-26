#!/usr/bin/env python3
"""
Standalone exact verifier for exported ternary (ZT) fast matrix multiplication schemes.
Checks every JSON in schemes/ against manifest.json using pure Python arbitrary-precision
integer arithmetic (no floating point, no third-party dependencies):
  1. SHA-256 integrity vs manifest.json.
  2. Strict schema & coefficient checks: n1 <= n2 <= n3, z2 == False, all entries exact int in {-1, 0, 1}.
  3. Exact Brent tensor identity over Z across all (n1*n2)*(n2*n3)*(n3*n1) equations (0 errors).
  4. Two adversarial negative controls per scheme (sign flip & dropped product -> must fail).
  5. 20 random exact integer matrix multiplications (entries in [-100000, 100000], max_err == 0).
  6. Optional official FastMatrixMultiplication Scheme.load() & literal Scheme.validate() cross-check.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict


def verify_scheme_file(json_path, expected_sha256=None, check_repo=None):
    t0 = time.time()
    with open(json_path, "rb") as fb:
        raw = fb.read()
    sha256 = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None:
        assert sha256 == expected_sha256, f"SHA-256 mismatch for {json_path}: {sha256} != {expected_sha256}"

    data = json.loads(raw.decode("utf-8"))
    n1, n2, n3 = data["n"]
    m = data["m"]
    assert n1 <= n2 <= n3, f"Unsorted dims: {data['n']}"
    assert data["z2"] is False, f"Expected z2=false, got {data['z2']}"
    u, v, w = data["u"], data["v"], data["w"]
    nn0, nn1, nn2 = n1 * n2, n2 * n3, n3 * n1
    assert len(u) == len(v) == len(w) == m

    vals = set()
    nnz = 0
    for mat, expected_len in ((u, nn0), (v, nn1), (w, nn2)):
        for row in mat:
            assert len(row) == expected_len
            for x in row:
                assert type(x) is int, f"Non-int entry {x!r}"
                assert x in (-1, 0, 1), f"Non-ternary entry {x!r}"
                vals.add(x)
                if x != 0:
                    nnz += 1
    assert vals == {-1, 0, 1}, f"Expected exact ternary set {{-1, 0, 1}}, got {vals}"
    expected_complexity = nnz - 2 * m - nn2
    assert data["complexity"] == expected_complexity, (
        f"Complexity mismatch: {data['complexity']} != {expected_complexity}"
    )

    u_nz = [[(i, row[i]) for i in range(nn0) if row[i] != 0] for row in u]
    v_nz = [[(j, row[j]) for j in range(nn1) if row[j] != 0] for row in v]

    def brent_errors(u_sparse, v_sparse, w_mat):
        errs = 0
        for k1 in range(n3):
            for k2 in range(n1):
                k = k1 * n1 + k2
                acc = defaultdict(int)
                for p in range(m):
                    wk = w_mat[p][k]
                    if wk == 0:
                        continue
                    vp = v_sparse[p]
                    for i, ui in u_sparse[p]:
                        wu = wk * ui
                        for j, vj in vp:
                            acc[(i, j)] += wu * vj
                expected = {(k2 * n2 + mid, mid * n3 + k1): 1 for mid in range(n2)}
                for key, val in acc.items():
                    if val != expected.pop(key, 0):
                        errs += 1
                for exp_v in expected.values():
                    if exp_v != 0:
                        errs += 1
        return errs

    total_eqs = nn0 * nn1 * nn2
    errs = brent_errors(u_nz, v_nz, w)
    assert errs == 0, f"Brent tensor identity FAILED with {errs} errors!"

    # Negative control 1: flip sign of first nonzero in u[0]
    bad_u = [list(r) for r in u_nz]
    i0, v0 = bad_u[0][0]
    bad_u[0][0] = (i0, -v0)
    neg1 = brent_errors(bad_u, v_nz, w)
    assert neg1 > 0, "Negative control 1 (sign flip) failed to detect corruption!"

    # Negative control 2: zero out w[0]
    bad_w = [list(r) for r in w]
    bad_w[0] = [0] * nn2
    neg2 = brent_errors(u_nz, v_nz, bad_w)
    assert neg2 > 0, "Negative control 2 (dropped product) failed to detect corruption!"

    # 20 random exact integer matrix multiplications
    rng = random.Random(20261226)
    for _ in range(20):
        A = [rng.randint(-100000, 100000) for _ in range(nn0)]
        B = [rng.randint(-100000, 100000) for _ in range(nn1)]
        prods = [
            sum(val * A[i] for i, val in u_nz[p]) * sum(val * B[j] for j, val in v_nz[p])
            for p in range(m)
        ]
        for i1 in range(n1):
            for j2 in range(n3):
                k = j2 * n1 + i1
                c_s = sum(w[p][k] * prods[p] for p in range(m) if w[p][k] != 0)
                c_r = sum(A[i1 * n2 + mid] * B[mid * n3 + j2] for mid in range(n2))
                assert c_s == c_r, f"Random matmul mismatch at ({i1}, {j2})"

    lit_ok = None
    if check_repo:
        if check_repo not in sys.path:
            sys.path.insert(0, check_repo)
        from src.schemes.scheme import Scheme

        sc = Scheme.load(json_path, validate=False)
        assert sc.n == [n1, n2, n3] and sc.m == m and sc.z2 is False
        assert sc.get_ring() == "ZT"
        assert sc.get_unique_values() == [-1, 0, 1]
        assert sc.complexity() == expected_complexity
        if total_eqs <= 300000:
            assert sc.validate() is True
            lit_ok = True
        else:
            lit_ok = "skipped_large"

    el = time.time() - t0
    print(
        f"[PASS] {n1}x{n2}x{n3} m={m} ZT | cplx={expected_complexity} | "
        f"eqs=0/{total_eqs:,} | neg=({neg1},{neg2}) | 20x matmul=0 | "
        f"repo_val={lit_ok} | sha256={sha256[:12]} ({el:.2f}s)"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=os.path.join(os.path.dirname(__file__), "manifest.json"))
    parser.add_argument("--check-repo", default=None, help="Path to FastMatrixMultiplication repo for Scheme.load cross-check")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(args.manifest))
    with open(args.manifest, "r", encoding="utf-8") as f:
        mf = json.load(f)

    print(f"Verifying {len(mf['schemes'])} schemes from {args.manifest}...")
    for rec in mf["schemes"]:
        jpath = os.path.join(base_dir, rec["json_file"])
        verify_scheme_file(jpath, expected_sha256=rec["sha256"], check_repo=args.check_repo)
    print(f"ALL {len(mf['schemes'])} SCHEMES VERIFIED 100% EXACT.")


if __name__ == "__main__":
    main()

import numpy as np
s = set()
for i in (1, 2, 3, 4):
    z = np.load(f"out/k3_bg{i}.npz")
    s.update(z["owner"].astype(str).tolist())
open("out/k3_owners.txt", "w").write("\n".join(sorted(s)))
print("owners", len(s))

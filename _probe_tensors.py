"""Probe Ornith tensor names for shared experts and MoE structure."""
from pathlib import Path
from gguf import GGUFReader

reader = GGUFReader(r"D:\LLM Models\Ornith-1.5-35B-A3B-IQ4_XS.gguf")

# Collect unique tensor name patterns
patterns = set()
shexp_tensors = []
gate_inp_tensors = []
exps_tensors = []
for t in reader.tensors:
    if "shexp" in t.name:
        shexp_tensors.append((t.name, t.n_bytes))
    if "gate_inp" in t.name:
        gate_inp_tensors.append((t.name, t.n_bytes))
    if "_exps" in t.name:
        exps_tensors.append(t.name)

print(f"Total tensors: {len(reader.tensors)}")
print(f"\nShared expert (shexp) tensors: {len(shexp_tensors)}")
for name, nb in shexp_tensors[:10]:
    print(f"  {name}: {nb / 1048576:.1f} MiB")
if len(shexp_tensors) > 10:
    print(f"  ... ({len(shexp_tensors)} total)")

print(f"\nRouter (gate_inp) tensors: {len(gate_inp_tensors)}")
for name, nb in gate_inp_tensors[:5]:
    print(f"  {name}: {nb / 1048576:.1f} MiB")

print(f"\nExpert (exps) tensor count: {len(exps_tensors)}")
# Show unique patterns
unique_exps = set()
for name in exps_tensors:
    parts = name.split(".")
    if len(parts) >= 3:
        unique_exps.add(f"{parts[1]}.{parts[2]}")
print(f"Unique expert tensor types: {sorted(unique_exps)}")
print(f"Per layer: {len(exps_tensors) / 40:.1f} tensors")

# Show first layer's expert tensors
print("\nFirst layer (blk.0) expert tensors:")
for name in exps_tensors:
    if name.startswith("blk.0."):
        t = next(t for t in reader.tensors if t.name == name)
        print(f"  {name}: {t.n_bytes / 1048576:.1f} MiB (shape: {t.shape})")

# Check for any other interesting tensors
print("\nNon-blk tensors:")
for t in reader.tensors:
    if not t.name.startswith("blk."):
        print(f"  {t.name}: {t.n_bytes / 1048576:.1f} MiB")
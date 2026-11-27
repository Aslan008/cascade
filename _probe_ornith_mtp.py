"""Probe Ornith model for MTP/nextn metadata and tensor layout."""
from gguf import GGUFReader

MODEL = r"D:\LLM Models\Ornith-1.5-35B-A3B-IQ4_XS.gguf"
reader = GGUFReader(MODEL)

arch = reader.get_field("general.architecture").contents()
print(f"Architecture: {arch}")

bc = reader.get_field(f"{arch}.block_count")
print(f"block_count: {bc.contents() if bc else 'N/A'}")

ne = reader.get_field(f"{arch}.nextn_predict_layers")
print(f"nextn_predict_layers: {ne.contents() if ne else 'NOT PRESENT'}")

ec = reader.get_field(f"{arch}.expert_count")
print(f"expert_count: {ec.contents() if ec else 'N/A'}")

eu = reader.get_field(f"{arch}.expert_used_count")
print(f"expert_used_count: {eu.contents() if eu else 'N/A'}")

print(f"\nTotal tensors: {len(reader.tensors)}")

# Find highest block number
max_blk = -1
for t in reader.tensors:
    if t.name.startswith("blk."):
        parts = t.name.split(".")
        try:
            bn = int(parts[1])
            if bn > max_blk:
                max_blk = bn
        except ValueError:
            pass
print(f"Highest block index: {max_blk}")

# List any tensors in blocks >= 40 (would be MTP)
print("\nTensors in blocks >= 40 (MTP candidates):")
for t in reader.tensors:
    if t.name.startswith("blk."):
        parts = t.name.split(".")
        try:
            bn = int(parts[1])
            if bn >= 40:
                print(f"  {t.name}  type={t.tensor_type.name}  bytes={int(t.n_bytes):,}")
        except ValueError:
            pass

# Also check for any non-blk tensors that might be MTP-related
print("\nNon-blk tensors with mtp/nextn in name:")
for t in reader.tensors:
    if not t.name.startswith("blk.") and any(s in t.name.lower() for s in ("mtp", "nextn", "draft")):
        print(f"  {t.name}  type={t.tensor_type.name}  bytes={int(t.n_bytes):,}")

# Print all metadata keys
print("\nAll metadata keys:")
for key in sorted(reader.fields.keys()):
    kl = key.lower()
    try:
        val = reader.get_field(key).contents()
        if any(s in kl for s in ("mtp", "nextn", "block", "expert", "layer", "arch")):
            print(f"  {key} = {val}")
    except Exception:
        if any(s in kl for s in ("mtp", "nextn", "block", "expert", "layer", "arch")):
            print(f"  {key} = <unreadable>")
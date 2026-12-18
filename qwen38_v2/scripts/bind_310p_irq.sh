#!/bin/bash
# Idempotent Ascend 310P3 (4x Atlas 300I Pro on 64-core Kunpeng-920) PCIe MSI IRQ binder.
# Pins all 4x 310P3 PCIe MSI IRQs strictly to reserved IRQ cores 0-1, 16-17, 32-33, 48-49
# (keeping SHM_HCCL OpenMP reduction cores 2-13, 18-29, 34-45, 50-61 completely IRQ-free).
#
# Usage:
#   sudo bash qwen38_v2/scripts/bind_310p_irq.sh
#   bash qwen38_v2/scripts/bind_310p_irq.sh --dry-run
#   bash qwen38_v2/scripts/bind_310p_irq.sh --check
set -euo pipefail

DRY_RUN=0
CHECK_ONLY=0
KEEP_IRQBALANCE="${KEEP_IRQBALANCE:-0}"
SYSFS_PCI_DIR="${SYSFS_PCI_DIR:-/sys/bus/pci/devices}"
PROC_IRQ_DIR="${PROC_IRQ_DIR:-/proc/irq}"
PROC_INTERRUPTS="${PROC_INTERRUPTS:-/proc/interrupts}"
IRQ_CORE_PAIRS_STR="${IRQ_CORE_PAIRS:-0-1,16-17,32-33,48-49}"

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --check) CHECK_ONLY=1; shift ;;
    --keep-irqbalance) KEEP_IRQBALANCE=1; shift ;;
    *) echo "Usage: $0 [--dry-run] [--check] [--keep-irqbalance]" >&2; exit 1 ;;
  esac
done

python3 - "$DRY_RUN" "$CHECK_ONLY" "$KEEP_IRQBALANCE" \
  "$SYSFS_PCI_DIR" "$PROC_IRQ_DIR" "$PROC_INTERRUPTS" "$IRQ_CORE_PAIRS_STR" <<'PY'
import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

dry_run = sys.argv[1] == "1"
check_only = sys.argv[2] == "1"
keep_irqbalance = sys.argv[3] == "1"
sysfs_pci = Path(sys.argv[4])
proc_irq = Path(sys.argv[5])
proc_interrupts = Path(sys.argv[6])
pair_specs = [s.strip() for s in sys.argv[7].split(",") if s.strip()]

HUAWEI_VENDOR = "0x19e5"
ASCEND_310P_DEVICES = {"0xd500", "0xd105"}


def parse_cpu_list(spec: str) -> list[int]:
    cpus: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = map(int, part.split("-", 1))
            cpus.extend(range(lo, hi + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def format_cpu_list(cpus: list[int]) -> str:
    cpus = sorted(set(cpus))
    if not cpus:
        return ""
    ranges: list[str] = []
    start = prev = cpus[0]
    for c in cpus[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
            start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ",".join(ranges)


def cpus_to_hex_mask(cpus: list[int], num_groups: int = 2) -> str:
    bits = 0
    for c in cpus:
        bits |= 1 << c
    max_cpu = max(cpus) if cpus else 0
    groups_needed = max(num_groups, (max_cpu // 32) + 1)
    words = [(bits >> (32 * g)) & 0xFFFFFFFF for g in range(groups_needed)]
    return ",".join(f"{w:08x}" for w in reversed(words))


def parse_hex_mask_to_cpus(mask_str: str) -> list[int]:
    cleaned = mask_str.strip().replace(",", "")
    if not cleaned:
        return []
    val = int(cleaned, 16)
    cpus = []
    bit = 0
    while val:
        if val & 1:
            cpus.append(bit)
        val >>= 1
        bit += 1
    return cpus


def discover_310p_bdfs() -> list[tuple[int, list[int], str, Path]]:
    found = []
    if sysfs_pci.is_dir():
        for dev_dir in sorted(sysfs_pci.iterdir(), key=lambda p: p.name):
            msi_dir = dev_dir / "msi_irqs"
            vendor_f = dev_dir / "vendor"
            device_f = dev_dir / "device"
            if not (msi_dir.is_dir() and vendor_f.is_file() and device_f.is_file()):
                continue
            vendor = vendor_f.read_text().strip().lower()
            device = device_f.read_text().strip().lower()
            if vendor != HUAWEI_VENDOR or device not in ASCEND_310P_DEVICES:
                continue
            numa = -1
            numa_f = dev_dir / "numa_node"
            if numa_f.is_file():
                try:
                    numa = int(numa_f.read_text().strip())
                except ValueError:
                    numa = -1
            local_cpus: list[int] = []
            cpulist_f = dev_dir / "local_cpulist"
            if cpulist_f.is_file():
                raw = cpulist_f.read_text().strip()
                if re.fullmatch(r"\d+(?:-\d+)?(?:,\s*\d+(?:-\d+)?)*", raw):
                    local_cpus = parse_cpu_list(raw)
            found.append((numa if numa >= 0 else 999, local_cpus, dev_dir.name.lower(), dev_dir))
    found.sort(key=lambda item: (item[0], item[2]))
    return found


pairs = [parse_cpu_list(p) for p in pair_specs]
if any(len(p) < 2 for p in pairs):
    print(f"ERROR: Each IRQ core pair must have >=2 cores: {pair_specs}", file=sys.stderr)
    sys.exit(1)

cards = discover_310p_bdfs()
if not cards:
    print(f"ERROR: No Ascend 310P3 PCIe devices with msi_irqs found under {sysfs_pci}", file=sys.stderr)
    sys.exit(1)

if not dry_run and not check_only and not keep_irqbalance and str(proc_irq) == "/proc/irq":
    if shutil.which("systemctl"):
        rc = subprocess.call(["systemctl", "is-active", "--quiet", "irqbalance"])
        if rc == 0:
            subprocess.check_call(["systemctl", "stop", "irqbalance"])
            print("[bind_310p_irq] Stopped active irqbalance.service")

sq_irqs: set[int] = set()
cq_irqs: set[int] = set()
if proc_interrupts.is_file():
    for line in proc_interrupts.read_text().splitlines():
        m = re.match(r"^\s*(\d+):", line)
        if not m:
            continue
        irq_num = int(m.group(1))
        if "sq_send_trigger_irq" in line:
            sq_irqs.add(irq_num)
        elif "cq_update_irq" in line:
            cq_irqs.add(irq_num)

used_pair_indices: set[int] = set()
card_assignments: list[tuple[str, Path, list[int]]] = []
for numa, local_cpus, bdf, dev_dir in cards:
    chosen_idx = None
    if local_cpus:
        local_set = set(local_cpus)
        for idx, pair in enumerate(pairs):
            if idx not in used_pair_indices and set(pair).issubset(local_set):
                chosen_idx = idx
                break
    if chosen_idx is None and 0 <= numa < len(pairs) and numa not in used_pair_indices:
        chosen_idx = numa
    if chosen_idx is None:
        for idx in range(len(pairs)):
            if idx not in used_pair_indices:
                chosen_idx = idx
                break
    if chosen_idx is None:
        chosen_idx = len(card_assignments) % len(pairs)
    used_pair_indices.add(chosen_idx)
    card_assignments.append((bdf, dev_dir, pairs[chosen_idx]))

updated = 0
unchanged = 0
mismatches = 0

for card_idx, (bdf, dev_dir, pair_cpus) in enumerate(card_assignments):
    msi_irqs = sorted(
        (int(p.name) for p in (dev_dir / "msi_irqs").iterdir() if p.name.isdigit())
    )
    card_sq = [irq for irq in msi_irqs if irq in sq_irqs]
    card_cq = set(irq for irq in msi_irqs if irq in cq_irqs)
    for sq in card_sq:
        if (sq + 1) in msi_irqs:
            card_cq.add(sq + 1)

    for irq in msi_irqs:
        irq_dir = proc_irq / str(irq)
        if not irq_dir.is_dir():
            continue
        if irq in card_sq:
            target_cpus = [pair_cpus[0]]
            role = "sq_send_trigger_irq"
        elif irq in card_cq:
            target_cpus = [pair_cpus[1]]
            role = "cq_update_irq"
        else:
            target_cpus = list(pair_cpus)
            role = "msi_irq"

        list_file = irq_dir / "smp_affinity_list"
        mask_file = irq_dir / "smp_affinity"
        target_list_str = format_cpu_list(target_cpus)

        cur_cpus: list[int] | None = None
        if list_file.is_file():
            raw_cur = list_file.read_text().strip()
            if raw_cur:
                cur_cpus = parse_cpu_list(raw_cur)
        elif mask_file.is_file():
            cur_cpus = parse_hex_mask_to_cpus(mask_file.read_text())

        if cur_cpus == target_cpus:
            unchanged += 1
            continue

        if check_only:
            print(
                f"[bind_310p_irq] MISMATCH card={card_idx} pci={bdf} irq={irq}({role}): "
                f"current={format_cpu_list(cur_cpus or [])} expected={target_list_str}",
                file=sys.stderr,
            )
            mismatches += 1
            continue

        existing_groups = 2
        if mask_file.is_file():
            raw_mask = mask_file.read_text().strip()
            if raw_mask:
                existing_groups = max(2, len(raw_mask.split(",")))
        hex_mask = cpus_to_hex_mask(target_cpus, num_groups=existing_groups)

        if dry_run:
            print(
                f"[bind_310p_irq] DRY-RUN card={card_idx} pci={bdf} irq={irq}({role}) "
                f"-> cpus={target_list_str} (mask={hex_mask})"
            )
        else:
            if list_file.is_file():
                list_file.write_text(target_list_str + "\n")
                if str(proc_irq) != "/proc/irq" and mask_file.is_file():
                    mask_file.write_text(hex_mask + "\n")
            elif mask_file.is_file():
                mask_file.write_text(hex_mask + "\n")
            print(
                f"[bind_310p_irq] BOUND card={card_idx} pci={bdf} irq={irq}({role}) "
                f"-> cpus={target_list_str} (mask={hex_mask})"
            )
        updated += 1

if check_only and mismatches > 0:
    sys.exit(2)

print(
    f"[bind_310p_irq] OK cards={len(card_assignments)} updated={updated} "
    f"unchanged={unchanged} pairs={','.join(format_cpu_list(c) for _, _, c in card_assignments)}"
)
PY

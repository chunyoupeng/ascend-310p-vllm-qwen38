"""Offline unit tests for Track A launcher OVERRIDE_GENERATION_CONFIG & idempotent 310P3 IRQ binder."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
LAUNCHER = SCRIPTS_DIR / "run_qwen38_27b_v034_310p.sh"
IRQ_BINDER = SCRIPTS_DIR / "bind_310p_irq.sh"


class TestTrackALauncherAndIrq(unittest.TestCase):
    def _run_launcher_mock_docker(self, extra_env: dict[str, str] | None = None, cli_args: list[str] | None = None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            model_dir = root / "model"
            work_dir = root / "work"
            patch_dir = work_dir / "patches"
            csrc_dir = work_dir / "csrc"
            shm_lib = root / "libshm_hccl_v7.so"
            captured = root / "docker_args.json"
            for d in (bin_dir, model_dir, patch_dir, csrc_dir):
                d.mkdir(parents=True, exist_ok=True)
            shm_lib.write_bytes(b"mock")

            fake_docker = bin_dir / "docker"
            fake_docker.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "if len(sys.argv) > 1 and sys.argv[1] == 'run':\n"
                "    with open(os.environ['MOCK_CAPTURED'], 'w') as f:\n"
                "        json.dump(sys.argv[1:], f)\n"
                "    print('cid123')\n"
                "elif len(sys.argv) > 1 and sys.argv[1] == 'ps':\n"
                "    print('mock|Up')\n"
            )
            fake_docker.chmod(fake_docker.stat().st_mode | stat.S_IEXEC)

            # Create a writable TMP home/models/.vllm_cache guard skip? No: launcher runs `mkdir -p /home/models/.vllm_cache`
            # In offline macOS /home is auto_master non-writable, so mock `mkdir` and `rm` in PATH for /home/models/.vllm_cache!
            fake_mkdir = bin_dir / "mkdir"
            fake_mkdir.write_text(
                "#!/bin/bash\n"
                "for arg in \"$@\"; do\n"
                "  if [[ \"$arg\" == /home/models* ]]; then exit 0; fi\n"
                "done\n"
                "exec /bin/mkdir \"$@\"\n"
            )
            fake_mkdir.chmod(fake_mkdir.stat().st_mode | stat.S_IEXEC)

            fake_rm = bin_dir / "rm"
            fake_rm.write_text(
                "#!/bin/bash\n"
                "for arg in \"$@\"; do\n"
                "  if [[ \"$arg\" == /dev/shm/* ]]; then exit 0; fi\n"
                "done\n"
                "exec /bin/rm \"$@\"\n"
            )
            fake_rm.chmod(fake_rm.stat().st_mode | stat.S_IEXEC)

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["MODEL_DIR"] = str(model_dir)
            env["WORK_DIR"] = str(work_dir)
            env["PATCH_DIR"] = str(patch_dir)
            env["CSRC_DIR"] = str(csrc_dir)
            env["SHM_LIB"] = str(shm_lib)
            env["MOCK_CAPTURED"] = str(captured)
            env.pop("OVERRIDE_GENERATION_CONFIG", None)
            if extra_env:
                env.update(extra_env)

            proc = subprocess.run(
                ["bash", str(LAUNCHER), *(cli_args or [])],
                env=env,
                capture_output=True,
                text=True,
            )
            args = json.loads(captured.read_text()) if captured.exists() else []
            return proc, args

    def test_launcher_default_and_override_generation_config(self):
        # 1. Baseline default preserved verbatim: '{"temperature": 1.0}'
        proc, args = self._run_launcher_mock_docker()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        idx = args.index("--override-generation-config")
        self.assertEqual(json.loads(args[idx + 1]), {"temperature": 1.0})

        # 2. Custom env OVERRIDE_GENERATION_CONFIG='{"temperature":0.6,"top_p":0.95,"top_k":20}'
        target_cfg = '{"temperature":0.6,"top_p":0.95,"top_k":20}'
        proc2, args2 = self._run_launcher_mock_docker({"OVERRIDE_GENERATION_CONFIG": target_cfg})
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        idx2 = args2.index("--override-generation-config")
        self.assertEqual(json.loads(args2[idx2 + 1]), {"temperature": 0.6, "top_p": 0.95, "top_k": 20})

        # 3. CLI flag --override-generation-config
        proc3, args3 = self._run_launcher_mock_docker(cli_args=["--override-generation-config", target_cfg])
        self.assertEqual(proc3.returncode, 0, proc3.stderr)
        idx3 = args3.index("--override-generation-config")
        self.assertEqual(json.loads(args3[idx3 + 1]), {"temperature": 0.6, "top_p": 0.95, "top_k": 20})

        # 4. Invalid JSON fails fast before docker launch
        proc_bad, args_bad = self._run_launcher_mock_docker({"OVERRIDE_GENERATION_CONFIG": "{bad_json"})
        self.assertNotEqual(proc_bad.returncode, 0)
        self.assertEqual(args_bad, [])

    def test_bind_310p_irq_idempotent_4card_kunpeng920(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_pci = root / "sys_pci"
            proc_irq = root / "proc_irq"
            proc_interrupts = root / "interrupts"
            sysfs_pci.mkdir()
            proc_irq.mkdir()

            cards = [
                ("0000:c1:00.0", "2", "32-47", [210, 211, 212]),
                ("0000:01:00.0", "0", "0-15", [110, 111, 112]),
                ("0000:81:00.0", "3", "48-63", [310, 311, 312]),
                ("0000:41:00.0", "1", "16-31", [160, 161, 162]),
            ]
            # Also add a non-Huawei PCIe device that must be ignored
            other = sysfs_pci / "0000:05:00.0"
            (other / "msi_irqs").mkdir(parents=True)
            (other / "vendor").write_text("0x8086\n")
            (other / "device").write_text("0x1572\n")
            (other / "msi_irqs" / "99").write_text("")
            (proc_irq / "99").mkdir()
            (proc_irq / "99" / "smp_affinity_list").write_text("0-63\n")
            (proc_irq / "99" / "smp_affinity").write_text("ffffffff,ffffffff\n")

            intr_lines = ["           CPU0       CPU1\n"]
            for bdf, numa, cpulist, irqs in cards:
                d = sysfs_pci / bdf
                (d / "msi_irqs").mkdir(parents=True)
                (d / "vendor").write_text("0x19e5\n")
                (d / "device").write_text("0xd500\n")
                (d / "numa_node").write_text(f"{numa}\n")
                (d / "local_cpulist").write_text(f"{cpulist}\n")
                for idx, irq in enumerate(irqs):
                    (d / "msi_irqs" / str(irq)).write_text("")
                    idir = proc_irq / str(irq)
                    idir.mkdir()
                    (idir / "smp_affinity_list").write_text("0-63\n")
                    (idir / "smp_affinity").write_text("ffffffff,ffffffff\n")
                    label = "sq_send_trigger_irq" if idx == 0 else ("cq_update_irq" if idx == 1 else "drv_msi")
                    intr_lines.append(f" {irq}: 100 0 GICv3-MSI {label}\n")
            proc_interrupts.write_text("".join(intr_lines))

            env = os.environ.copy()
            env.update({
                "SYSFS_PCI_DIR": str(sysfs_pci),
                "PROC_IRQ_DIR": str(proc_irq),
                "PROC_INTERRUPTS": str(proc_interrupts),
            })

            # --check fails before binding
            chk0 = subprocess.run(["bash", str(IRQ_BINDER), "--check"], env=env, capture_output=True, text=True)
            self.assertEqual(chk0.returncode, 2)

            # --dry-run reports 12 updates without modifying files
            dry = subprocess.run(["bash", str(IRQ_BINDER), "--dry-run"], env=env, capture_output=True, text=True)
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertIn("updated=12 unchanged=0", dry.stdout)
            self.assertEqual((proc_irq / "110" / "smp_affinity_list").read_text().strip(), "0-63")

            # First real run binds all 12 MSI IRQs across the 4 cards
            run1 = subprocess.run(["bash", str(IRQ_BINDER)], env=env, capture_output=True, text=True)
            self.assertEqual(run1.returncode, 0, run1.stderr)
            self.assertIn("cards=4 updated=12 unchanged=0 pairs=0-1,16-17,32-33,48-49", run1.stdout)

            expected = {
                110: ("0", "00000000,00000001"),
                111: ("1", "00000000,00000002"),
                112: ("0-1", "00000000,00000003"),
                160: ("16", "00000000,00010000"),
                161: ("17", "00000000,00020000"),
                162: ("16-17", "00000000,00030000"),
                210: ("32", "00000001,00000000"),
                211: ("33", "00000002,00000000"),
                212: ("32-33", "00000003,00000000"),
                310: ("48", "00010000,00000000"),
                311: ("49", "00020000,00000000"),
                312: ("48-49", "00030000,00000000"),
            }
            for irq, (exp_list, exp_mask) in expected.items():
                self.assertEqual((proc_irq / str(irq) / "smp_affinity_list").read_text().strip(), exp_list)
                self.assertEqual((proc_irq / str(irq) / "smp_affinity").read_text().strip(), exp_mask)
            # Non-Huawei IRQ untouched
            self.assertEqual((proc_irq / "99" / "smp_affinity_list").read_text().strip(), "0-63")

            # Second run is strictly idempotent (updated=0 unchanged=12) and --check passes 0
            run2 = subprocess.run(["bash", str(IRQ_BINDER)], env=env, capture_output=True, text=True)
            self.assertEqual(run2.returncode, 0, run2.stderr)
            self.assertIn("cards=4 updated=0 unchanged=12", run2.stdout)

            chk1 = subprocess.run(["bash", str(IRQ_BINDER), "--check"], env=env, capture_output=True, text=True)
            self.assertEqual(chk1.returncode, 0, chk1.stderr)


if __name__ == "__main__":
    unittest.main()

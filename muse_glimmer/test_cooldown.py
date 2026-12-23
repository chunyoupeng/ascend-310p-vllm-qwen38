import contextlib
import io
import json
import subprocess
import sys
import unittest
from unittest.mock import patch

from muse_glimmer import cooldown


def table(temps=(41, 42, 43, 44)):
    # Synthetic npu-smi summary: chip rows use different device numbers.
    rows = ["| NPU     Name     | Health   | Power(W)   Temp(C)    Hugepages-Usage(page) |",
            "| Chip    Device   | Bus-Id   | AICore(%)  Memory-Usage(MB)                 |"]
    for i, temp in enumerate(temps):
        rows.append(f"| {i}       310P3    | OK       | 21.8       {temp}          0 / 0 |")
        rows.append(f"| 0       {i * 2}        | 0000:01  | 0          12222 / 21504 |")
    return "\n".join(rows)


class TemperatureTest(unittest.TestCase):
    def test_summary_not_device_or_memory_rows(self):
        text = table((59.5, 60, 81, 42)).replace("21.8", "NA")
        self.assertEqual(cooldown.parse_temperatures(text), {0: 59.5, 1: 60, 2: 81, 3: 42})

    def test_never_accept_partial_or_ambiguous_data(self):
        for text in (table([40] * 3), table([40] * 5), table().replace("Temp(C)", "Temp(F)"),
                     table().replace("1       310P3", "0       310P3"),
                     table().replace("41          0 / 0", "            99 / 42"),
                     table().replace("310P3", "910A", 1), table().replace("OK", "Fault", 1),
                     table([0, 40, 42, 43]), table(["NA", 40, 42, 43])):
            with self.subTest(text=text), self.assertRaises(ValueError):
                cooldown.parse_temperatures(text)


class GateTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(cooldown.os.environ)
        env.start()
        self.addCleanup(env.stop)
        cooldown.os.environ.pop('MUSE_LAB_MAX_C', None)
        clock = patch.object(cooldown, "time")
        self.addCleanup(clock.stop)
        self.clock = clock.start()
        self.now = 0.0
        self.clock.monotonic.side_effect = lambda: self.now
        self.clock.sleep.side_effect = self.advance

    def advance(self, seconds):
        self.now += seconds

    def test_all_hosts_must_be_cool_in_same_sweep(self):
        def run(cmd, **kwargs):
            if cmd[0] == "ssh":
                self.assertIn("hw@node", cmd)
                self.assertIn("9221", cmd)
                self.assertIn("BatchMode=yes", cmd)
                values = (60, 42, 41)
            else:
                self.assertEqual(cmd, ["npu-smi", "info"])
                values = (41, 81, 59)
            return subprocess.CompletedProcess(cmd, 0, table([42, 43, values[int(self.now)], 44]))

        with patch.object(subprocess, "run", side_effect=run) as probe:
            result = cooldown.wait_until_cool(["hw@node"], interval=1)
        self.assertTrue(result.ready)
        self.assertEqual(result.elapsed_s, 2)
        self.assertEqual(result.polls, 3)
        self.assertEqual(probe.call_count, 6)
        self.assertEqual(result.temperatures_c["local"][2], 59)
        self.assertEqual(result.temperatures_c["hw@node"][2], 41)

    def test_lab_temperature_is_opt_in_and_exclusive(self):
        for limit in (68, 75):
            with self.subTest(limit=limit), patch.dict(cooldown.os.environ, MUSE_LAB_MAX_C=str(limit)):
                with patch.object(cooldown, '_probe', side_effect=[{0: limit}, {0: limit - .5}]):
                    result = cooldown.wait_until_cool()
                self.assertTrue(result.ready)
                self.assertEqual((result.polls, result.max_c_exclusive), (2, limit))
                with patch.object(cooldown, '_probe', return_value={0: 80}):
                    stopped = cooldown.wait_until_cool()
                self.assertFalse(stopped.ready)
                self.assertEqual(stopped.polls, 1)
                self.assertIn('inspection', stopped.error)
        with patch.dict(cooldown.os.environ, MUSE_LAB_MAX_C='85'), self.assertRaises(ValueError):
            cooldown.wait_until_cool()

    def test_hot_timeout_caps_sleep(self):
        with patch.object(cooldown, "_probe", return_value={0: 60, 1: 58, 2: 42, 3: 39}):
            result = cooldown.wait_until_cool(timeout=7, interval=5)
        self.assertFalse(result.ready)
        self.assertEqual(result.polls, 2)
        self.assertEqual(result.elapsed_s, 7)
        self.assertIn("timeout", result.error)

    def test_no_stale_reading_after_timeout_or_ssh_failure(self):
        for err in (subprocess.CalledProcessError(255, ["ssh"]),
                    subprocess.TimeoutExpired("ssh", 5), FileNotFoundError("npu-smi")):
            with self.subTest(error=err), patch.object(subprocess, "run", side_effect=[
                subprocess.CompletedProcess([], 0, table([42, 43, 81, 44])), err,
            ]):
                result = cooldown.wait_until_cool()
                self.assertFalse(result.ready)
                self.assertEqual(result.temperatures_c, {})
                self.assertEqual(result.polls, 2)

    def test_stale_even_if_cool(self):
        def slow(cmd, **kwargs):
            self.advance(6)
            return subprocess.CompletedProcess(cmd, 0, table())

        with patch.object(subprocess, "run", side_effect=slow):
            result = cooldown.wait_until_cool()
        self.assertFalse(result.ready)
        self.assertIn("expired", result.error)

    def test_reject_invalid_controls_before_probing(self):
        for kwargs in (dict(timeout=float("nan")), dict(interval=0), dict(port=-1),
                       dict(peers=["local"]), dict(peers=["-oProxyCommand=x"])):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                cooldown.wait_until_cool(**kwargs)

    def test_cli_status_and_json_agree(self):
        for summary, expected in ((table(), 0), (table([40]), 1)):
            proc = subprocess.CompletedProcess([], 0, summary)
            with patch.object(sys, "argv", ["cooldown.py"]), \
                    patch.object(subprocess, "run", return_value=proc), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cooldown.main(), expected)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["ready"], expected == 0)
            self.assertTrue(payload["sampled_at"].endswith("+00:00"))


if __name__ == "__main__":
    unittest.main()

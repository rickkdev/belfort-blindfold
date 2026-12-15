import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

if all(importlib.util.find_spec(package) for package in ("belfort_ml", "belfort_ml_client")):
    import httpx
    import run_eml_ckks_test as runner
else:
    runner = None


@unittest.skipIf(runner is None, "Belfort eML SDKs are not installed")
class EncryptedBenchmarkTest(unittest.TestCase):
    def test_cli_rejects_missing_paid_deploy_confirmation(self):
        stderr = io.StringIO()
        with (
            patch("sys.argv", ["run_eml_ckks_test.py"]),
            patch.object(runner, "prepare_batch") as prepare,
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as error,
        ):
            runner.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--confirm-paid-deploy", stderr.getvalue())
        self.assertIn("CONTRIBUTING.md", stderr.getvalue())
        prepare.assert_not_called()

    def test_run_encrypted_rejects_missing_paid_deploy_confirmation(self):
        with (
            patch.object(runner.belfort_ml, "Provider") as provider,
            self.assertRaisesRegex(runner.BenchmarkError, "CONTRIBUTING.md"),
        ):
            runner.run_encrypted("test", MagicMock(), Path("."), [], Path("results.json"))
        provider.assert_not_called()

    def test_selects_only_balanced_held_out_spamassassin_rows(self):
        labels = np.tile([0, 1], 60)
        sources = np.array(["sms"] * 10 + ["spamassassin"] * 110)
        held_out = np.arange(5, 100)
        rows = runner.select_batch(labels, sources, held_out)
        np.testing.assert_array_equal(rows, runner.select_batch(labels, sources, held_out))
        np.testing.assert_array_equal(np.bincount(labels[rows]), [20, 20])
        self.assertEqual(len(set(rows)), 40)
        self.assertTrue(set(rows) <= set(held_out))
        self.assertTrue(np.all(sources[rows] == "spamassassin"))
        with self.assertRaisesRegex(runner.BenchmarkError, "at least 20"):
            runner.select_batch(labels, sources, held_out[:0])

    def test_measures_only_successful_inference_bodies(self):
        sizes = runner.InferenceSizes()
        sizes.client.close()
        sizes.client = httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200 if request.content else 400, content=b"answer")
            )
        )
        with httpx.Client(transport=sizes, base_url="https://example.test/api/v1") as client:
            client.post("client/keys", content=b"evaluation keys")
            self.assertIsNone(sizes.sizes)
            answer = client.post("client/infer", content=b"input")
            self.assertEqual(answer.content, b"answer")
            self.assertEqual(sizes.sizes, (5, 6))
            client.post("client/infer", content=b"")
            self.assertIsNone(sizes.sizes)

    def test_transport_honors_environment_proxies_and_bypass(self):
        received = []

        class ProxyHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(self.path)
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"answer")

            def do_CONNECT(self):
                received.append(self.path)
                self.send_response(403)
                self.end_headers()

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), ProxyHandler) as server:
            proxy = f"http://127.0.0.1:{server.server_port}"
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                with patch.dict(
                    os.environ,
                    {"HTTP_PROXY": proxy, "HTTPS_PROXY": proxy, "NO_PROXY": "127.0.0.1"},
                    clear=True,
                ):
                    sizes = runner.InferenceSizes()
                    with httpx.Client(transport=sizes, timeout=2) as client:
                        url = "http://example.test/client/infer"
                        self.assertEqual(client.post(url, content=b"input").content, b"answer")
                        self.assertEqual(sizes.sizes, (5, 6))
                        client.post(f"{proxy}/client/infer", content=b"input").raise_for_status()
                        with self.assertRaises(httpx.ProxyError):
                            client.get("https://example.test/")
                self.assertEqual(received, [url, "/client/infer", "example.test:443"])
            finally:
                server.shutdown()
                worker.join()

    def test_lifecycle_stops_before_releasing_on_success_and_errors(self):
        for failure in (
            None,
            "build",
            "create",
            "load",
            "wait",
            "score",
            "stop timeout",
            "release",
        ):
            with self.subTest(failure=failure):
                self.exercise_lifecycle(failure)

    def exercise_lifecycle(self, failure):
        events = []
        admin, once, client = MagicMock(), MagicMock(), MagicMock()
        providers = [provider.__enter__.return_value for provider in (admin, once)]
        provider, single_attempt = providers
        model = provider.models.create.return_value
        model.id = "model"
        minted = model.create_client.return_value
        minted.c_id = "key"
        minted.token = "mock-client-token"
        model.clients.return_value = [SimpleNamespace(id="key", size_bytes=4096)]
        item = SimpleNamespace(id="deploy", c_id="key", status="starting")
        created = runner.Deploy(id=item.id, m_id=model.id, _deploys=single_attempt.deploys)
        batch = SimpleNamespace(
            model=object(), labels=np.array([0, 1]), threshold=0.0, checksums={}
        )
        scores = [
            runner.Score(
                i, f"req_{i}", logit, logit, 0.5, 0.5, bool(i), bool(i), 0, 1, 2, 3, 4, 5, 6
            )
            for i, logit in enumerate((-1.0, 1.0))
        ]

        def stop():
            events.append("stop")
            item.status = "stopping" if failure == "stop timeout" else "stopped"

        item.stop = stop

        def stop_request(method, path):
            self.assertEqual((method, path), ("DELETE", "/deploys/deploy"))
            stop()
            return {"status": item.status}

        provider.deploys._transport.request.side_effect = stop_request

        def refresh():
            if item.status == "starting":
                item.status = "ready"
                events.append("ready")
            return item

        item.refresh = refresh

        def action(name):
            def record(*args, **kwargs):
                events.append(name)
                if failure == name:
                    raise RuntimeError(name)
                if name == "score":
                    return scores
                if name == "create":
                    return created
                return {"d_id": item.id} if name == "wait" else item

            return record

        provider.deploys.list.side_effect = lambda **kwargs: [item] if kwargs else []
        provider.deploys.get.side_effect = action("observe")
        single_attempt.deploys.create.side_effect = action("create")
        item.load_keys = MagicMock(side_effect=action("load"))
        live_client = client.__enter__.return_value
        live_client.fetch_code.side_effect = action("build")
        live_client.publish_keys.side_effect = action("publish")
        live_client.wait_until_ready.side_effect = action("wait")
        live_client.release.side_effect = action("release")
        client.__exit__.side_effect = lambda *args: events.append("close")

        def status(_deploy_id):
            events.append("poll stop")
            if failure in (None, "stop timeout", "release"):
                checkpoint = json.loads(output.read_text())
                self.assertEqual(checkpoint["teardown"]["status"], "stop_requested")
                self.assertFalse(checkpoint["teardown"]["client_released"])
                self.assertEqual(checkpoint["email_count"], 2)
                self.assertEqual(checkpoint["logit_abs_diff"]["max"], 0)
            else:
                self.assertFalse(output.exists())
            return {"status": item.status}

        provider.deploys._status.side_effect = status
        provider.credits.get.return_value = {"used": 2, "reserved": 0}
        provider.deploys._record.return_value = {"credits_used": 1}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(runner.belfort_ml, "Provider", side_effect=[admin, once]) as providers,
            patch.object(runner.belfort_ml, "compile"),
            patch.object(runner, "Client", return_value=client),
            patch.object(runner, "InferenceSizes"),
            patch.object(runner, "score_batch", side_effect=action("score")),
            patch.object(runner, "STOP_TIMEOUT", 0),
        ):
            output = Path(directory) / "results.json"
            if failure == "stop timeout":
                with self.assertRaisesRegex(runner.BenchmarkError, "did not report stopped"):
                    runner.run_encrypted(
                        "test", batch, Path("."), [], output, confirm_paid_deploy=True
                    )
                self.assertEqual(
                    json.loads(output.read_text())["teardown"]["status"], "stop_requested"
                )
                self.assertTrue(json.loads(output.read_text())["teardown"]["client_released"])
            elif failure:
                with self.assertRaisesRegex(RuntimeError, failure):
                    runner.run_encrypted(
                        "test", batch, Path("."), [], output, confirm_paid_deploy=True
                    )
                if failure == "release":
                    self.assertFalse(json.loads(output.read_text())["teardown"]["client_released"])
            else:
                report = runner.run_encrypted(
                    "test", batch, Path("."), [], output, confirm_paid_deploy=True
                )
                self.assertEqual(report["evaluation_key_bytes"], 4096)
                final = json.loads(output.read_text())["teardown"]
                self.assertEqual(final["status"], "stopped")
                self.assertEqual(final["active_deployments"], 0)
                self.assertTrue(final["client_released"])
                self.assertEqual(final["account_credits_used"], 2)
                self.assertEqual(final["account_credits_reserved"], 0)
                self.assertEqual(final["deployment_credits_used"], 1)
            self.assertEqual(providers.call_args.kwargs["max_retries"], 0)
        if failure == "build":
            single_attempt.deploys.create.assert_not_called()
            self.assertEqual(events, ["build", "release", "close"])
        else:
            single_attempt.deploys.create.assert_called_once_with(
                "model",
                max_lifetime=1800,
                idle_timeout=900,
                key_set=minted,
                wait=False,
                dev_mode=False,
            )
            self.assertEqual(events[-4:], ["stop", "poll stop", "release", "close"])
            self.assertEqual(events[:3], ["build", "publish", "create"])
            if failure == "create":
                provider.deploys._transport.request.assert_not_called()
                provider.deploys.list.assert_any_call(m_id="model")
                provider.deploys.get.assert_not_called()
                item.load_keys.assert_not_called()
            else:
                provider.deploys._transport.request.assert_called_once_with(
                    "DELETE", "/deploys/deploy"
                )
                single_attempt.deploys._transport.request.assert_not_called()
                provider.deploys.get.assert_called_once_with(item.id)
                item.load_keys.assert_called_once_with(minted, timeout=120)
                self.assertEqual(events[3:6], ["observe", "ready", "load"])
            if failure is None:
                self.assertEqual(events[6:8], ["wait", "score"])

    def test_wait_logs_progress_changes_and_ready(self):
        deploy = MagicMock(status="starting", id="deploy")

        def refresh():
            if deploy.refresh.call_count == 4:
                deploy.status = "ready"

        deploy.refresh.side_effect = refresh
        provider = MagicMock()
        provider.deploys._status.side_effect = [
            {"status": "starting", "progress": {"step": step}}
            for step in ("provisioning", "provisioning", "booting")
        ]
        output = io.StringIO()
        with patch.object(runner.time, "sleep"), redirect_stdout(output):
            runner.wait_for_deploy(provider, deploy)
        self.assertEqual(output.getvalue().count("looking for a GPU instance"), 1)
        self.assertIn("booting the GPU instance", output.getvalue())
        self.assertIn("ready after", output.getvalue())

    def test_wait_reports_terminal_failure_and_timeout(self):
        deploy = MagicMock(status="starting", id="deploy")
        provider = MagicMock()
        provider.deploys._status.return_value = {
            "status": "failed",
            "error": {"code": "launch_failed", "message": "failed to boot"},
        }
        with self.assertRaisesRegex(runner.BenchmarkError, "launch_failed.*failed to boot"):
            runner.wait_for_deploy(provider, deploy)
        provider.deploys._status.return_value = {"status": "starting"}
        with (
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(
                runner.BenchmarkError,
                "did not reach ready within 0s",
            ),
        ):
            runner.wait_for_deploy(provider, deploy, timeout=0)

    def test_diagnostic_preserves_error_and_omits_credentials(self):
        error = RuntimeError(
            "Failed with private-key private-token https://example.test/?sig=signed-value "
            "Bearer other-token"
        )
        error.code = "launch_failed"
        error.status_code = 503
        output = io.StringIO()
        with redirect_stderr(output):
            runner.log_failure("GPU startup", error, ("private-key", "private-token"))
        self.assertIn("code=launch_failed, http_status=503", output.getvalue())
        for secret in ("private-key", "private-token", "signed-value", "other-token"):
            self.assertNotIn(secret, output.getvalue())


if __name__ == "__main__":
    unittest.main()

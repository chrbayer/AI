#!/usr/bin/env python3
"""Unit tests for llmctl's Python helpers — the parts with rules of their own:
which models a workflow needs, how text is split into pieces to speak, how audio
is levelled, and how a transcript is cleaned on its way through the proxy.

    tests/test_python.py            all of them
    tests/test_python.py -k voice   the usual unittest options

Nothing here touches a GPU, a model or the network. tts_server needs flask and
numpy, proxy.py needs flask and requests; a helper whose imports are missing is
skipped rather than failed, so the rest still runs.
"""
import base64
import io
import contextlib
import shutil
import json
import os
import re
import warnings
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import comfyui_models as cm                                        # stdlib only
import anthropic_compat as ac                                       # stdlib only
sys.path.insert(0, str(ROOT / "comfyui"))
import variants                                                     # noqa: E402

ts: Any = None          # typed loosely: a missing import skips its tests below
proxy: Any = None
images: Any = None
try:
    import images_server as images                                 # flask, requests
except ImportError:
    pass
try:
    import tts_server as ts                                        # flask, numpy
except ImportError:
    pass
try:
    import proxy                                                   # flask, requests
except ImportError:
    pass
darkroom: Any = None
try:
    import darkroom_server as darkroom                               # flask, requests, pillow
except ImportError:
    pass


def workflow(*models) -> dict[str, Any]:
    """A workflow in ComfyUI's shape, with one loader per model entry."""
    return {"nodes": [{"id": i, "type": "Loader", "properties": {"models": [m]}}
                      for i, m in enumerate(models)]}


class Workflows(unittest.TestCase):
    def test_models_are_keyed_by_directory_and_name(self):
        wf = workflow({"name": "a.safetensors", "url": "https://x/a", "directory": "vae"})
        self.assertEqual(list(cm.refs(wf)), ["vae/a.safetensors"])

    def test_a_model_without_a_directory_is_ignored(self):
        wf = workflow({"name": "a.safetensors", "url": "https://x/a"})
        self.assertEqual(cm.refs(wf), {})

    def test_models_inside_subgraphs_count(self):
        wf = workflow()
        wf["definitions"] = {"subgraphs": [workflow(
            {"name": "b.safetensors", "url": "https://x/b", "directory": "loras"})]}
        self.assertEqual(list(cm.refs(wf)), ["loras/b.safetensors"])

    def test_workflows_sharing_a_model_name_it_once(self):
        m = {"name": "a.safetensors", "url": "https://x/a", "directory": "vae"}
        urls, users = cm.collect([("one.json", workflow(m)), ("two.json", workflow(m))])
        self.assertEqual(list(urls), ["vae/a.safetensors"])
        self.assertEqual(users["vae/a.safetensors"], ["one.json", "two.json"])

    def test_two_urls_for_one_file_are_both_kept(self):
        a = {"name": "a.safetensors", "url": "https://x/a", "directory": "vae"}
        b = dict(a, url="https://y/a")
        urls, _ = cm.collect([("one.json", workflow(a)), ("two.json", workflow(b))])
        self.assertEqual(urls["vae/a.safetensors"], ["https://x/a", "https://y/a"])


class Urls(unittest.TestCase):
    def test_a_file_url_gives_repo_revision_and_path(self):
        m = cm.HF_URL.match("https://huggingface.co/org/repo/resolve/main/dir/f.safetensors")
        assert m
        self.assertEqual(m.groups(), ("org/repo", "main", "dir/f.safetensors"))

    def test_a_repo_url_is_not_a_file_url(self):
        url = "https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz"
        self.assertIsNone(cm.HF_URL.match(url))
        repo = cm.HF_REPO.match(url)
        assert repo
        self.assertEqual(repo.groups(), ("Qwen/Qwen3-TTS-Tokenizer-12Hz", None))

    def test_a_repo_url_may_pin_a_revision(self):
        pinned = cm.HF_REPO.match("https://huggingface.co/a/b/tree/abc123")
        assert pinned
        self.assertEqual(pinned.groups(), ("a/b", "abc123"))

    def test_a_civitai_token_goes_into_the_query(self):
        out = cm.with_token("https://civitai.com/api/download/models/1?fileId=2", "SECRET")
        self.assertIn("token=SECRET", out)
        self.assertIn("fileId=2", out)


class OtherHosts(unittest.TestCase):
    """outdated checks a model from Civitai or a plain download host too."""

    def run_outdated(self, sources, quick=False):
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            wf, models = Path(d) / "wf", Path(d) / "models"
            wf.mkdir(); (models / "loras").mkdir(parents=True)
            ms = [{"name": n, "url": u, "directory": "loras"} for n, u in
                  (("c.safetensors", "https://civitai.com/api/download/models/7?fileId=8"),
                   ("p.pt", "https://download.pytorch.org/m/p.pt"))]
            (wf / "w.json").write_text(json.dumps(workflow(*ms)))
            (models / "loras" / "c.safetensors").write_bytes(b"civitai")
            (models / "loras" / "p.pt").write_bytes(b"pytorch")
            out = io.StringIO()
            with mock.patch.object(cm, "other_source", side_effect=lambda u: sources[u.split("/")[2]]), \
                 mock.patch.dict(os.environ, {"LLMCTL_CHECKSUMS": str(Path(d) / "sums")}), \
                 contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                rc = cm.cmd_outdated(wf, models, quick=quick)
            return rc, out.getvalue()

    def test_civitai_by_its_hash_and_a_plain_host_by_size_and_date(self):
        sha = hashlib.sha256(b"civitai").hexdigest()
        ok = {"civitai.com": (7, sha, "2026-05-07"), "download.pytorch.org": (7, None, "2022-07-12")}
        rc, out = self.run_outdated(ok)
        self.assertEqual(rc, 0)
        self.assertIn("2 models checked by SHA-256: 2 current, 0 changed", out)
        self.assertNotIn("not checkable", out)
        moved = {"civitai.com": (7, "0" * 64, "2026-11-01"), "download.pytorch.org": (9, None, "2022-07-12")}
        rc, out = self.run_outdated(moved)
        self.assertEqual(rc, 1)
        self.assertIn("loras/c.safetensors: other content on civitai.com", out)
        self.assertIn("loras/p.pt: 7 bytes here, 9 on download.pytorch.org", out)

    def test_a_host_that_cannot_be_reached_leaves_the_file_unchecked(self):
        def boom(u):
            raise OSError("HTTP 503")
        from unittest import mock
        with mock.patch.object(cm, "other_source", side_effect=boom):
            rc, out = self.run_outdated({})
        self.assertEqual(rc, 0)
        self.assertIn("2 not checkable", out)

    def test_civitai_is_asked_for_the_files_hash_without_any_token(self):
        from unittest import mock
        seen = []
        version = {"updatedAt": "2026-05-07T03:21:58Z", "files": [
            {"id": 1, "primary": True, "sizeKB": 1.0, "hashes": {"SHA256": "AA"}},
            {"id": 8, "sizeKB": 761914.7421875, "hashes": {"SHA256": "00DB"}}]}
        def urlopen(req, timeout=None):
            seen.append(req)
            return contextlib.nullcontext(io.BytesIO(json.dumps(version).encode()))
        with mock.patch.object(cm.urllib.request, "urlopen", urlopen):
            got = cm.other_source("https://civitai.com/api/download/models/7?fileId=8")
        self.assertEqual(got, (780200696, "00db", "2026-05-07"))
        self.assertEqual(seen[0].full_url, "https://civitai.com/api/v1/model-versions/7")
        self.assertIsNone(seen[0].get_header("Authorization"))


class PackRelease(unittest.TestCase):
    """A custom node pack's newest Comfy Registry release, found as a commit."""

    def test_the_release_is_the_first_commit_that_carries_its_version(self):
        import subprocess
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            def git(*a):
                return subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a],
                                      check=True, capture_output=True, text=True).stdout.strip()
            git("init", "-q")
            commits = []
            for v, note in (("1.0", "a"), ("1.1", "b"), ("1.1", "c"), ("1.2", "d")):
                Path(d, "pyproject.toml").write_text(f'[project]\nname = "my-pack"  # id\nversion = "{v}"\n')
                Path(d, "note").write_text(note)
                git("add", "-A"); git("commit", "-qm", note)
                commits.append(git("rev-parse", "HEAD"))
            seen = []
            versions = [{"version": "1.2", "createdAt": "2026-10-05T00:00:00Z", "deprecated": True},
                        {"version": "1.1", "createdAt": "2026-10-01T04:00:00Z", "status": "NodeVersionStatusFlagged"},
                        {"version": "1.0", "createdAt": "2026-09-01T00:00:00Z", "status": "NodeVersionStatusActive"}]
            def urlopen(req, timeout=None):
                seen.append(req.full_url)
                return contextlib.nullcontext(io.BytesIO(json.dumps(versions).encode()))
            with mock.patch.object(cm.urllib.request, "urlopen", urlopen):
                got = cm.pack_release(d, "HEAD")
            self.assertEqual(seen, ["https://api.comfy.org/nodes/my-pack/versions"])
            # 1.2 is withdrawn; 1.1 came with the second commit, not the third
            self.assertEqual(got, (commits[1], "1.1", "2026-10-01", "flagged"))
            versions[1]["version"] = "9.9"                    # in no commit: nothing to move to
            with mock.patch.object(cm.urllib.request, "urlopen", urlopen):
                self.assertIsNone(cm.pack_release(d, "HEAD"))


class NodePackLabel(unittest.TestCase):
    """update comfy: what it says about a pack at, past or before its release."""

    def test_at_the_release_it_says_the_release_not_past_the_pin(self):
        import subprocess
        src = (ROOT / "llmctl").read_text()
        fns = "\n".join(re.search(rf"^{f}\(\) {{\n.*?^}}$", src, re.M | re.S)[0]
                        for f in ("_node_pack_tag", "_comfyui_custom_nodes"))
        with tempfile.TemporaryDirectory() as d:
            origin, share, base = Path(d, "origin"), Path(d, "share"), Path(d, "base")
            def git(where, *a):
                return subprocess.run(["git", "-C", str(where), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                                      check=True, capture_output=True, text=True).stdout.strip()
            origin.mkdir(); git(origin, "init", "-q")
            commits = []
            for note in ("pin", "fix", "release", "later"):
                Path(origin, "note").write_text(note)
                git(origin, "add", "-A"); git(origin, "commit", "-qm", note)
                commits.append(git(origin, "rev-parse", "HEAD"))
            pin, _, release, later = commits
            share.mkdir(); (share / "custom_nodes.txt").write_text(f"pack  {origin}  {pin}\n")
            script = Path(d, "release.py"); script.write_text(f"print('{release} 3.0.18 2026-10-18 active')\n")
            git(d, "clone", "-q", str(origin), str(base / "custom_nodes" / "pack"))
            def run(head):
                git(base / "custom_nodes" / "pack", "checkout", "-q", head)
                out = subprocess.run(["bash", "-c", fns + "\n_comfyui_pip() { :; }\n_comfyui_custom_nodes"],
                                     env=dict(os.environ, COMFYUI_SHARE=str(share), c_base=str(base),
                                              COMFYUI_TMP=d, COMFYUI_MODELS_SCRIPT=str(script)),
                                     capture_output=True, text=True, check=True).stdout
                return out.strip(), git(base / "custom_nodes" / "pack", "rev-parse", "HEAD")
            out, head = run(release)
            self.assertEqual(head, release)
            self.assertIn("at 3.0.18 (", out); self.assertIn("(unchanged)", out); self.assertNotIn("past the pin", out)
            out, head = run(later)
            self.assertEqual(head, later)
            self.assertIn("past the pin", out)
            out, head = run(pin)
            self.assertEqual(head, release)
            self.assertIn("at 3.0.18 (", out); self.assertNotIn("unchanged", out)


class PresentAndSize(unittest.TestCase):
    def test_a_file_is_present_a_missing_one_is_not(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.safetensors"
            self.assertFalse(cm.present(f))
            f.write_bytes(b"x" * 10)
            self.assertTrue(cm.present(f))
            self.assertEqual(cm.size(f), 10)

    def test_a_model_directory_counts_when_it_has_something_in_it(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d) / "repo"
            repo.mkdir()
            self.assertFalse(cm.present(repo))          # an empty one is a failed download
            (repo / "model.safetensors").write_bytes(b"x" * 5)
            (repo / "config.json").write_bytes(b"{}")
            self.assertTrue(cm.present(repo))
            self.assertEqual(cm.size(repo), 7)


@unittest.skipIf(ts is None, "tts_server needs flask and numpy")
class Speaking(unittest.TestCase):
    def test_the_first_sentence_goes_out_on_its_own(self):
        text = "Erster Satz. Zweiter Satz. Dritter Satz."
        self.assertEqual(ts.sentences(text)[0], "Erster Satz.")

    def test_without_chunking_sentences_are_grouped(self):
        text = "Erster Satz. Zweiter Satz. Dritter Satz."
        self.assertEqual(ts.sentences(text, first_alone=False), [text.replace(". ", ". ")])

    def test_a_group_stays_under_the_limit(self):
        text = " ".join(f"Satz Nummer {i} steht hier." for i in range(60))
        for chunk in ts.sentences(text):
            self.assertLessEqual(len(chunk), max(ts.CHUNK_CHARS, len("Satz Nummer 59 steht hier.")))

    def test_every_word_survives_the_split(self):
        text = "Hallo! Wie geht es dir? Mir geht es gut: wirklich gut; danke."
        self.assertEqual(" ".join(ts.sentences(text)).split(), text.split())

    def test_empty_text_gives_no_pieces(self):
        self.assertEqual(ts.sentences("   "), [])

    def test_stop_ends_an_engine_that_ignores_sigterm(self):
        import subprocess
        engine = ts.ServerEngine.__new__(ts.ServerEngine)
        engine.proc = subprocess.Popen(
            [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                                   "print('up', flush=True); time.sleep(60)"], stdout=subprocess.PIPE)
        self.addCleanup(engine.proc.stdout.close)
        self.addCleanup(engine.proc.kill)
        engine.proc.stdout.readline()
        with self.assertLogs("tts_server", "WARNING"):
            engine.stop()
        self.assertEqual(engine.proc.returncode, -9)


@unittest.skipIf(ts is None, "tts_server needs flask and numpy")
class Loudness(unittest.TestCase):
    def test_a_quiet_signal_is_brought_up_to_the_target(self):
        import numpy as np
        x = np.full(24000, 0.01, dtype=np.float32)
        y, gain = ts.normalize(x, -20.0)
        self.assertAlmostEqual(float(20 * np.log10(np.sqrt(np.mean(y ** 2)))), -20.0, places=3)
        self.assertGreater(gain, 0)

    def test_peaks_stay_under_the_ceiling(self):
        import numpy as np
        x = np.zeros(24000, dtype=np.float32)
        x[::100] = 0.9                                   # loud peaks, quiet overall
        y, _ = ts.normalize(x, -20.0)
        self.assertLessEqual(float(np.abs(y).max()),
                             10 ** (ts.PEAK_CEILING_DBFS / 20) + 1e-6)

    def test_silence_is_left_alone(self):
        import numpy as np
        x = np.zeros(1000, dtype=np.float32)
        y, gain = ts.normalize(x, -20.0)
        self.assertEqual(gain, 0.0)
        self.assertTrue((y == 0).all())

    def test_a_streamed_wav_header_says_the_length_is_unknown(self):
        self.assertIn(b"\xff\xff\xff\xff", ts.wav_header())
        self.assertNotIn(b"\xff\xff\xff\xff", ts.wav_header(1000))

    def test_the_header_carries_the_sample_rate(self):
        import struct
        self.assertEqual(struct.unpack("<I", ts.wav_header(0)[24:28])[0], ts.SAMPLE_RATE)


@unittest.skipIf(proxy is None, "proxy.py needs flask and requests")
class Transcripts(unittest.TestCase):
    def test_the_language_header_is_taken_off(self):
        text, lang = proxy._split_transcript("language German<asr_text>Guten Tag.")
        self.assertEqual(text, "Guten Tag.")
        self.assertEqual(lang, "German")

    def test_text_without_a_header_is_left_alone(self):
        text, lang = proxy._split_transcript("Guten Tag.")
        self.assertEqual(text, "Guten Tag.")
        self.assertIsNone(lang)

    def test_an_unknown_language_is_reported_as_none(self):
        text, lang = proxy._split_transcript("language None<asr_text>...")
        self.assertEqual(text, "...")
        self.assertIsNone(lang)


@unittest.skipIf(proxy is None, "proxy.py needs flask and requests")
class TranslateImages(unittest.TestCase):
    """gufo speaks the Messages API but refuses images there and has no
    count_tokens: with LLM_TRANSLATE_MESSAGES=images only those are translated."""
    IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}

    def setUp(self):
        self.saved = proxy.TRANSLATE_MESSAGES, proxy.TRANSLATE_IMAGES
        proxy.TRANSLATE_MESSAGES, proxy.TRANSLATE_IMAGES = False, True

    def tearDown(self):
        proxy.TRANSLATE_MESSAGES, proxy.TRANSLATE_IMAGES = self.saved

    def body(self, *content):
        return {"messages": [{"role": "user", "content": list(content) or "Hi"}]}

    def test_text_and_tools_pass_through(self):
        tool = {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "text", "text": "ok"}]}
        self.assertFalse(proxy.translates("v1/messages", self.body()))
        self.assertFalse(proxy.translates("v1/messages", self.body(tool)))

    def test_an_image_is_translated_also_inside_a_tool_result(self):
        self.assertTrue(proxy.translates("v1/messages", self.body(self.IMAGE)))
        tool = {"type": "tool_result", "tool_use_id": "t", "content": [self.IMAGE]}
        self.assertTrue(proxy.translates("v1/messages", self.body(tool)))

    def test_count_tokens_is_answered_here(self):
        self.assertTrue(proxy.translates("v1/messages/count_tokens", self.body()))

    def test_other_paths_and_translate_off(self):
        self.assertFalse(proxy.translates("v1/chat/completions", self.body(self.IMAGE)))
        proxy.TRANSLATE_IMAGES = False
        self.assertFalse(proxy.translates("v1/messages", self.body(self.IMAGE)))


@unittest.skipIf(proxy is None, "proxy.py needs flask and requests")
class Defaults(unittest.TestCase):
    """Loom takes no effort, samplers or cap at its start: the proxy fills them in
    where a request is silent, also on its way from the Messages API."""

    def setUp(self):
        self.saved = {k: getattr(proxy, k) for k in ("DEFAULTS", "EFFORT_MAP", "TRANSLATE_MESSAGES", "KNOWN_MODELS")}
        self.post, self.request = proxy.requests.post, proxy.requests.request
        proxy.DEFAULTS, proxy.EFFORT_MAP = {"reasoning_effort": "low", "temperature": 0.3, "max_tokens": 100}, {"xhigh": "max"}
        proxy.TRANSLATE_MESSAGES, proxy.KNOWN_MODELS = True, {}
        self.sent = []

        class Answer:
            status_code, headers, raw = 200, {}, None
            def json(self):
                return {"choices": [{"message": {"content": "Ja."}, "finish_reason": "stop"}], "usage": {}}
            def iter_content(self, *a, **k):
                return iter([b"{}"])
            def close(self):
                pass
        proxy.requests.post = lambda url, json=None, **k: self.sent.append(json) or Answer()
        proxy.requests.request = lambda method, url, json=None, **k: self.sent.append(json) or Answer()

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(proxy, k, v)
        proxy.requests.post, proxy.requests.request = self.post, self.request

    def ask(self, path, **body):
        r = proxy.app.test_client().post(path, json={"model": "m", "messages": [{"role": "user", "content": "Hi"}], **body})
        self.assertEqual(r.status_code, 200, r.get_data())
        return self.sent[-1]

    def test_a_silent_request_gets_them(self):
        sent = self.ask("/v1/chat/completions")
        self.assertEqual((sent["reasoning_effort"], sent["temperature"], sent["max_tokens"]), ("low", 0.3, 100))

    def test_a_requests_own_values_win(self):
        sent = self.ask("/v1/chat/completions", reasoning_effort="high", temperature=0, max_completion_tokens=5)
        self.assertEqual((sent["reasoning_effort"], sent["temperature"]), ("high", 0))
        self.assertNotIn("max_tokens", sent)

    def test_a_messages_request_is_translated_with_them(self):
        sent = self.ask("/v1/messages", max_tokens=7)
        self.assertEqual((sent["reasoning_effort"], sent["max_tokens"]), ("low", 7))

    def test_the_effort_is_renamed(self):
        self.assertEqual(self.ask("/v1/messages", max_tokens=7, output_config={"effort": "max"})["reasoning_effort"], "max")


@unittest.skipIf(proxy is None, "proxy.py needs flask and requests")
class WrongModel(unittest.TestCase):
    """Ports belong to slots: a request naming a model llmctl knows but the slot
    does not run went to the wrong port and is refused; unknown names pass."""
    KNOWN = {"flash": ["halogen-qwen3.8-flash-next", "halogen-qwen3.8-flash-next"],
             "qwen": ["qwen", "HauhauCS/Qwen3.8-27B"],
             "qwen-gufo": ["qwen-gufo", "HauhauCS/Qwen3.8-27B"],
             "comfy": ["comfy", ""]}

    def setUp(self):
        self.saved = proxy.KNOWN_MODELS, proxy._served_ids
        proxy.KNOWN_MODELS = self.KNOWN
        self.serving, self.asked = {"halogen-qwen3.8-flash-next"}, []
        proxy._served_ids = lambda refresh=False: self.asked.append(refresh) or self.serving

    def tearDown(self):
        proxy.KNOWN_MODELS, proxy._served_ids = self.saved

    def test_another_known_model_is_refused(self):
        self.assertEqual(proxy.wrong_model({"model": "qwen"}), "halogen-qwen3.8-flash-next")
        self.assertEqual(self.asked, [False, True])     # asked again before refusing

    def test_any_name_of_the_served_entry_passes(self):
        for name in ("flash", "halogen-qwen3.8-flash-next"):
            self.assertIsNone(proxy.wrong_model({"model": name}))

    def test_entries_sharing_an_alias_count_as_one(self):
        self.serving = {"qwen-gufo"}
        self.assertIsNone(proxy.wrong_model({"model": "HauhauCS/Qwen3.8-27B"}))
        self.assertIsNone(proxy.wrong_model({"model": "qwen"}))

    def test_unknown_or_missing_names_pass(self):
        for body in ({"model": "qwen3.8"}, {"model": ""}, {}, {"model": 3}, None):
            self.assertIsNone(proxy.wrong_model(body))

    def test_no_say_when_the_backend_serves_nothing_known(self):
        self.serving = set()
        self.assertIsNone(proxy.wrong_model({"model": "qwen"}))
        self.serving = {"something-else"}
        self.assertIsNone(proxy.wrong_model({"model": "qwen"}))

    def test_the_refusal_speaks_the_clients_api(self):
        with proxy.app.app_context():
            r = proxy._wrong_model_response("v1/messages", "qwen", "halogen-qwen3.8-flash-next")
            self.assertEqual(r.status_code, 400)
            self.assertEqual(json.loads(r.get_data())["error"]["type"], "invalid_request_error")
            self.assertIn("'flash'", json.loads(r.get_data())["error"]["message"])
            r = proxy._wrong_model_response("v1/chat/completions", "qwen", "halogen-qwen3.8-flash-next")
            self.assertEqual(json.loads(r.get_data())["error"]["code"], "model_not_found")


@unittest.skipIf(darkroom is None, "darkroom_server.py needs flask, requests and pillow")
class Darkroom(unittest.TestCase):
    """The phone page's server: what a picture becomes before the image API sees
    it, and what each action asks the image API for."""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        darkroom.ARGS.data, darkroom.ARGS.api, darkroom.ARGS.timeout = self.tmp.name, "http://api", 10
        darkroom.ARGS.comfy = "http://comfy"
        darkroom.jobs_dir().mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def jpeg(self, w, h, orientation=None):
        from PIL import Image
        buf = io.BytesIO()
        exif = Image.Exif()
        if orientation:
            exif[274] = orientation
        Image.new("RGB", (w, h), (90, 90, 90)).save(buf, "JPEG", exif=exif)
        return buf.getvalue()

    def test_keep_tones_undoes_the_lift_but_not_the_shadow_removal(self):
        from PIL import Image, ImageDraw, ImageEnhance
        # A warm table, a hard shadow over its left third; the "model" takes the
        # shadow out and lifts and greys everything, as Qwen-Image Edit does.
        original = Image.new("RGB", (300, 200), (200, 140, 80))
        ImageDraw.Draw(original).rectangle((0, 0, 99, 199), fill=(80, 56, 32))
        lifted = Image.new("RGB", (300, 200), (200, 140, 80)).point(lambda v: round(255 * (v / 255) ** 0.7))
        lifted = ImageEnhance.Color(lifted).enhance(0.7)
        kept = darkroom.keep_tones(original, lifted)
        lit, shade = kept.getpixel((250, 100)), kept.getpixel((40, 100))
        for got, want in zip(lit, (200, 140, 80)):
            self.assertLess(abs(got - want), 12)                  # brightness and colour back
        self.assertGreater(sum(shade), sum((80, 56, 32)) + 200)    # the shadow stays gone

    def test_keep_tones_leaves_a_result_alone_that_was_not_lifted(self):
        from PIL import Image
        picture = Image.new("RGB", (120, 80), (120, 90, 60))
        self.assertEqual(darkroom.keep_tones(picture, picture.copy()).tobytes(), picture.tobytes())

    def test_a_new_job_waits_only_for_what_really_comes_first(self):
        # Every job starts queued; until the worker claims it there is nothing
        # ahead of it, and the page says "getting ready", not "something else".
        def job(jid, state, created):
            darkroom.job_path(jid).mkdir()
            darkroom.write_job({"id": jid, "state": state, "created": created})
            return darkroom.read_job(jid)
        first = job("a1", "queued", 1)
        self.assertEqual(darkroom.public(first)["ahead"], 0)
        job("b2", "running", 0)
        self.assertEqual(darkroom.public(first)["ahead"], 1)
        second = job("c3", "queued", 2)
        self.assertEqual((darkroom.public(second)["position"], darkroom.public(second)["ahead"]), (2, 2))

    def test_a_phone_photo_is_turned_upright_by_its_exif(self):
        _, name, size = darkroom.fit(self.jpeg(400, 300, orientation=6), "background")
        self.assertEqual((name, size), ("input.jpg", (300, 400)))

    def test_the_upscaler_gets_a_quarter_of_its_output(self):
        self.assertEqual(darkroom.fit(self.jpeg(4000, 3000), "upscale")[2], (1024, 768))

    def test_an_edit_is_held_to_its_pixel_budget(self):
        w, h = darkroom.fit(self.jpeg(4000, 3000), "restore")[2]
        self.assertLessEqual(w * h, darkroom.EDIT_PIXELS)
        self.assertGreater(w * h, darkroom.EDIT_PIXELS * 0.98)

    def test_a_small_picture_is_not_enlarged(self):
        self.assertEqual(darkroom.fit(self.jpeg(640, 480), "colorize")[2], (640, 480))

    def test_transparency_stays_png(self):
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGBA", (50, 40), (0, 0, 0, 0)).save(buf, "PNG")
        self.assertEqual(darkroom.fit(buf.getvalue(), "edit")[1], "input.png")

    def test_what_is_no_picture_is_refused(self):
        with self.assertRaises(darkroom.Refused):
            darkroom.fit(b"not a picture", "colorize")

    def test_a_job_id_cannot_leave_the_jobs_directory(self):
        for bad in ("../x", "", "a/b", "x.json"):
            with self.assertRaises(darkroom.Refused):
                darkroom.job_path(bad)

    def post(self, **form):
        """A job made through the endpoint, as the page makes it; its id(s)."""
        client = darkroom.app.test_client()
        data = {k: v for k, v in form.items() if not k.startswith("_")}
        for key in ("image", "image2", "mask", "audio"):
            if key in data:
                data[key] = (io.BytesIO(data[key]), key + {"mask": ".png", "audio": ".wav"}.get(key, ".jpg"))
        r = client.post("/darkroom/api/jobs", data=data, content_type="multipart/form-data")
        while not darkroom._queue.empty():
            darkroom._queue.get_nowait()
        return r

    def sent(self, **form):
        """What run_job sends to the image API for a job made from this form:
        (path, form fields or JSON, the files' field names)."""
        from unittest import mock
        from PIL import Image
        form.setdefault("image", self.jpeg(64, 64))
        if form.get("action") == "generate":
            del form["image"]
        r = self.post(**form)
        self.assertEqual(r.status_code, 200, r.get_json())
        jid = r.get_json()[0]["id"]
        buf = io.BytesIO()
        Image.new("RGB", (64, 64)).save(buf, "PNG")
        reply = mock.Mock(status_code=200)
        reply.json.return_value = {"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}], "seed": 7}
        with mock.patch.object(darkroom.requests, "post", return_value=reply) as post:
            darkroom.run_job(jid)
        self.assertEqual(darkroom.read_job(jid)["state"], "done", darkroom.read_job(jid).get("error"))
        kw = post.call_args.kwargs
        files = [name for name, _ in kw.get("files") or []]
        return post.call_args.args[0], kw.get("data") or kw.get("json"), files

    def test_colorize_keeps_its_prompt_and_adds_the_colours(self):
        _, form, _ = self.sent(action="colorize", text="red dress")
        self.assertEqual(form["model"], "qwen-image-21-colorize-turbo")
        self.assertTrue(form["prompt"].startswith("The same photograph in natural colour"))
        self.assertTrue(form["prompt"].endswith(", red dress"))

    def test_best_takes_the_slower_workflow(self):
        self.assertEqual(self.sent(action="restore", quality="best")[1]["model"], "qwen-image-21")
        self.assertEqual(self.sent(action="detail", quality="best")[1]["model"], "flux2-klein-9b-detailer")

    def test_sharpen_asks_the_edit_model_to_sharpen_and_add_nothing(self):
        path, form, _ = self.sent(action="sharpen")
        self.assertEqual(form["model"], "qwen-image-21-turbo")
        self.assertIn("do not add, remove or redraw anything", form["prompt"])
        self.assertNotIn("people", form["prompt"])         # named, they were drawn into a photo without any
        self.assertEqual(darkroom.RECIPES["recipe-blur"]["steps"], ["sharpen", "upscale"])
        self.assertIn("glass pane", self.sent(action="glass")[1]["prompt"])

    def test_remove_tells_the_edit_model_what_goes(self):
        _, form, _ = self.sent(action="remove", text="den Mülleimer")
        self.assertEqual(form["model"], "qwen-image-21-turbo")
        # all of it, and what is behind: told less, the model drew a half-seen person whole
        self.assertTrue(form["prompt"].startswith("Entferne den Mülleimer vollständig aus dem Foto, so dass nichts "
                                                  "davon übrig bleibt, und fülle die Stelle mit dem, was dahinter ist."))

    def test_a_free_edit_sends_the_words_and_the_chosen_model(self):
        _, form, _ = self.sent(action="edit", text="Mach den Himmel rot", model="flux2-klein-9b")
        self.assertEqual((form["prompt"], form["model"]), ("Mach den Himmel rot", "flux2-klein-9b"))

    def test_the_upscaler_gets_no_prompt(self):
        self.assertNotIn("prompt", self.sent(action="upscale")[1])

    def test_two_pictures_go_as_image_list(self):
        _, _, files = self.sent(action="edit", text="Bild 1 in Bild 2", image2=self.jpeg(80, 60))
        self.assertEqual(files, ["image[]", "image[]"])

    def test_a_one_picture_model_refuses_a_second(self):
        r = self.post(action="edit", text="x", model="flux2-klein-9b", image=self.jpeg(64, 64), image2=self.jpeg(64, 64))
        self.assertEqual(r.status_code, 400)

    def test_expand_pads_the_chosen_sides_with_its_own_prompt(self):
        _, form, _ = self.sent(action="expand", sides="tall")
        self.assertEqual(json.loads(form["pad"]), {"left": 0, "right": 0, "top": 256, "bottom": 256})
        self.assertIn("panoramic", form["prompt"])

    def mask(self, w, h, box):
        from PIL import Image, ImageDraw
        m = Image.new("RGBA", (w, h), (0, 0, 0, 255))
        if box:
            ImageDraw.Draw(m).rectangle(box, fill=(0, 0, 0, 0))
        buf = io.BytesIO()
        m.save(buf, "PNG")
        return buf.getvalue()

    def test_a_painted_mask_goes_along_at_the_pictures_size(self):
        from PIL import Image
        r = self.post(action="paint", text="eine Vase", image=self.jpeg(4000, 3000),
                      mask=self.mask(400, 300, (100, 100, 200, 200)))
        jid = r.get_json()[0]["id"]
        m = Image.open(darkroom.job_path(jid) / "mask.png")
        self.assertEqual(m.size, (2048, 1536))
        self.assertEqual(m.getpixel((768, 768))[3], 0)       # inside the marked place: redrawn
        self.assertEqual(m.getpixel((10, 10))[3], 255)       # outside: kept
        self.assertIn("mask", self.sent(action="paint", text="x", mask=self.mask(64, 64, (0, 0, 20, 20)))[2])

    def test_paint_needs_a_marked_place(self):
        self.assertEqual(self.post(action="paint", text="x", image=self.jpeg(64, 64)).status_code, 400)
        r = self.post(action="paint", text="x", image=self.jpeg(64, 64), mask=self.mask(64, 64, None))
        self.assertEqual(r.status_code, 400)

    def test_generate_makes_one_job_per_picture(self):
        r = self.post(action="generate", text="ein Fuchs", model="flux2-dev", aspect="16:9", n="3")
        jobs = r.get_json()
        self.assertEqual(len(jobs), 3)
        self.assertEqual({j["size"] for j in jobs}, {"1344x768"})
        path, body, _ = self.sent(action="generate", text="ein Fuchs", model="z-image-turbo")
        self.assertTrue(path.endswith("/v1/images/generations"))
        self.assertEqual((body["model"], body["prompt"]), ("z-image-turbo", "ein Fuchs"))

    def test_uncensored_swaps_where_there_is_a_variant(self):
        self.assertEqual(self.sent(action="generate", text="x", model="z-image-turbo", uncensored="1")[1]["model"],
                         "z-image-turbo-nsfw")
        self.assertEqual(self.sent(action="edit", text="x", uncensored="1")[1]["model"], "qwen-image-21-heretic-turbo")
        self.assertEqual(self.sent(action="upscale", uncensored="1")[1]["model"], "seedvr2-7b-upscale")

    def test_starting_comfyui_beside_a_big_model_asks_first(self):
        from unittest import mock
        client = darkroom.app.test_client()
        with mock.patch.object(darkroom, "mem_available_gib", return_value=20.0), \
             mock.patch.object(darkroom.threading, "Thread") as thread:
            r = client.post("/darkroom/api/comfy", json={"action": "start"})
            self.assertEqual((r.status_code, r.get_json()["code"]), (409, "memory"))
            thread.assert_not_called()
            r = client.post("/darkroom/api/comfy", json={"action": "start", "force": True})
            self.assertEqual(r.status_code, 200)
            thread.assert_called_once()
        darkroom._comfy.update(state=None)

    def test_the_prompt_library_fits_the_actions(self):
        data = darkroom.app.test_client().get("/darkroom/api/prompts").get_json()
        self.assertGreater(len(data["prompts"]), 40)
        titles = [p["title"] for p in data["prompts"]]
        self.assertEqual(len(titles), len(set(titles)))
        for p in data["prompts"]:
            with self.subTest(p["title"]):
                self.assertIn(p["action"], set(darkroom.ACTIONS) | {"generate"})
                self.assertIn(p["topic"], data["topics"])
                self.assertEqual(p["text"].count("["), p["text"].count("]"))
                self.assertTrue(p["tags"] and all(t == t.lower() for t in p["tags"]))
                opts = p.get("options", {})
                self.assertLessEqual(set(opts), {"sides", "style", "keep"})
                self.assertIn(opts.get("sides", "wide"), darkroom.SIDES)
                self.assertIn(opts.get("style", "watercolour"), darkroom.STYLES)
                # a template for an action with a fixed prompt would never be used
                if p["action"] != "generate":
                    self.assertIsNotNone(darkroom.ACTIONS[p["action"]]["text"])

    def test_own_templates_are_kept_listed_first_and_deleted(self):
        client = darkroom.app.test_client()
        r = client.post("/darkroom/api/prompts", json={
            "title": "  Mehr   Himmel bitte ", "action": "expand", "text": "Weiter Himmel",
            "options": {"sides": "top", "style": "oil", "keep": "1"}})
        self.assertEqual(r.status_code, 201)
        own = r.get_json()
        # only what Erweitern has is kept
        self.assertEqual((own["title"], own["options"]), ("Mehr Himmel bitte", {"sides": "top"}))
        client.post("/darkroom/api/prompts", json={"title": "Fuchs", "action": "generate", "text": "Ein Fuchs"})
        data = client.get("/darkroom/api/prompts").get_json()
        self.assertEqual(data["topics"][0], darkroom.OWN_TOPIC)
        self.assertEqual([p["title"] for p in data["prompts"][:2]], ["Fuchs", "Mehr Himmel bitte"])
        self.assertTrue(all(p["own"] and p["topic"] == darkroom.OWN_TOPIC for p in data["prompts"][:2]))
        self.assertFalse(data["prompts"][2].get("own"))
        self.assertEqual(client.delete(f"/darkroom/api/prompts/{own['id']}").status_code, 200)
        self.assertEqual(client.delete(f"/darkroom/api/prompts/{own['id']}").status_code, 404)
        self.assertEqual([p["title"] for p in darkroom.own_prompts()], ["Fuchs"])

    def test_an_own_template_needs_a_title_and_an_action_with_text(self):
        from unittest import mock
        client = darkroom.app.test_client()
        for body in ({"title": "", "action": "edit", "text": "x"},
                     {"title": "t", "action": "edit", "text": " "},
                     {"title": "t", "action": "upscale", "text": "x"},
                     {"title": "t", "action": "nope", "text": "x"},
                     {"title": "t", "action": "edit", "text": "x" * 2001}):
            with self.subTest(body=body):
                self.assertEqual(client.post("/darkroom/api/prompts", json=body).status_code, 400)
        with mock.patch.object(darkroom, "OWN_MAX", 1):
            self.assertEqual(client.post("/darkroom/api/prompts", json={"title": "a", "action": "edit", "text": "x"}).status_code, 201)
            self.assertEqual(client.post("/darkroom/api/prompts", json={"title": "b", "action": "edit", "text": "x"}).status_code, 409)

    def test_varianten_make_a_job_each_and_only_where_words_steer(self):
        r = self.post(action="edit", text="Lass ihn lächeln", n="3", image=self.jpeg(64, 64))
        ids = [j["id"] for j in r.get_json()]
        self.assertEqual(len(set(ids)), 3)
        for jid in ids:
            self.assertTrue((darkroom.job_path(jid) / "input.jpg").is_file())
        self.assertEqual(len(self.post(action="edit", text="x", n="9", image=self.jpeg(64, 64)).get_json()),
                         darkroom.VARIANTS_MAX)
        self.assertEqual(len(self.post(action="colorize", n="3", image=self.jpeg(64, 64)).get_json()), 1)
        self.assertEqual(len(self.post(action="animate", n="3", image=self.jpeg(64, 64)).get_json()), 1)

    def test_variants_belong_together_and_one_is_kept(self):
        jobs = self.post(action="edit", text="x", n="3", image=self.jpeg(64, 64)).get_json()
        self.assertEqual(len({j["group"] for j in jobs}), 1)
        self.assertEqual([(j["variant"], j["variants"]) for j in jobs], [(1, 3), (2, 3), (3, 3)])
        self.assertNotIn("group", self.post(action="edit", text="x", image=self.jpeg(64, 64)).get_json()[0])
        client = darkroom.app.test_client()
        keep = jobs[1]["id"]
        self.assertEqual(client.post(f"/darkroom/api/jobs/{keep}/keep").status_code, 409)   # the others still wait
        for j in jobs:
            darkroom.update_job(j["id"], state="done")
        r = client.post(f"/darkroom/api/jobs/{keep}/keep")
        self.assertEqual(sorted(r.get_json()["deleted"]), sorted([jobs[0]["id"], jobs[2]["id"]]))
        self.assertFalse(darkroom.job_path(jobs[0]["id"]).exists())
        self.assertIsNone(darkroom.read_job(keep)["group"])
        self.assertEqual(client.post(f"/darkroom/api/jobs/{keep}/keep").status_code, 409)   # no variant any more

    def test_expanding_a_short_wish(self):
        from unittest import mock
        client = darkroom.app.test_client()
        darkroom.ARGS.expand_slot, darkroom.ARGS.expand_port, darkroom.ARGS.expand_model = 0, 8004, "gemma-moe"
        self.assertEqual(client.post("/darkroom/api/expand", data={"action": "restyle", "text": "x"}).status_code, 501)
        darkroom.ARGS.expand_slot = 4
        sent = []

        def post(url, json=None, timeout=None):
            sent.append((url, json))
            return mock.Mock(json=lambda: {"choices": [{"message": {"content": '"Derselbe Raum als Almhütte: Holzwände."'}}]})
        with mock.patch.object(darkroom, "ensure_expander") as ensure, \
             mock.patch.object(darkroom.requests, "post", side_effect=post):
            r = client.post("/darkroom/api/expand", data={"action": "restyle", "text": "Als Almhütte",
                                                           "image": (io.BytesIO(self.jpeg(64, 48)), "a.jpg")},
                            content_type="multipart/form-data")
            self.assertEqual(r.get_json()["text"], "Derselbe Raum als Almhütte: Holzwände.")
            ensure.assert_called_once()
            url, body = sent[0]
            self.assertEqual(url, "http://127.0.0.1:8004/v1/chat/completions")
            self.assertIn("German", body["messages"][0]["content"])
            user = body["messages"][1]["content"]
            self.assertTrue(user[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            self.assertIn("The wish: Als Almhütte", user[1]["text"])
            r = client.post("/darkroom/api/expand", data={"action": "generate", "text": "a fox"},
                            headers={"X-Darkroom-Lang": "en"})
            self.assertIn("English", sent[1][1]["messages"][0]["content"])
            self.assertEqual(len(sent[1][1]["messages"][1]["content"]), 1)          # no picture for Create
            self.assertEqual(client.post("/darkroom/api/expand", data={"action": "upscale", "text": "x"}).status_code, 400)
            self.assertEqual(client.post("/darkroom/api/expand", data={"action": "paint", "text": ""}).status_code, 400)
        with mock.patch.object(darkroom, "expander_state", return_value=False):
            r = client.post("/darkroom/api/expand", data={"action": "generate", "text": "a fox"})
            self.assertEqual(r.get_json()["error"], "Auf Slot 4 läuft ein anderes Modell")
        with mock.patch.object(darkroom, "expander_state", return_value=None), \
             mock.patch.object(darkroom, "mem_available_gib", return_value=12.0):
            r = client.post("/darkroom/api/expand", data={"action": "generate", "text": "a fox"}, headers={"X-Darkroom-Lang": "en"})
            self.assertEqual(r.get_json()["error"], "Only 12 GiB of memory free; the language model needs about 30 GB")
        darkroom.ARGS.expand_slot = 0

    def test_lyrics_are_written_for_the_song_from_a_few_words_or_the_photo(self):
        from unittest import mock
        client = darkroom.app.test_client()
        darkroom.ARGS.expand_slot, darkroom.ARGS.expand_port, darkroom.ARGS.expand_model = 4, 8004, "gemma-moe"
        sent = []

        def post(url, json=None, timeout=None):
            sent.append(json)
            return mock.Mock(json=lambda: {"choices": [{"message": {"content": "[Verse]\nHeute ist ein schöner Tag" * 40}}]})
        with mock.patch.object(darkroom, "ensure_expander"), mock.patch.object(darkroom.requests, "post", side_effect=post):
            r = client.post("/darkroom/api/expand", data={"action": "lyrics", "text": "Geburtstag von Oma", "style": "schlager",
                                                           "seconds": "30", "image": (io.BytesIO(self.jpeg(64, 48)), "a.jpg")},
                            content_type="multipart/form-data")
            self.assertEqual(len(r.get_json()["text"]), darkroom.LYRICS_MAX)
            system, user = sent[0]["messages"][0]["content"], sent[0]["messages"][1]["content"]
            self.assertIn("German schlager song", system)
            self.assertIn("about 9 short lines", system)
            self.assertTrue(user[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            self.assertEqual(user[1]["text"], "The wish: Geburtstag von Oma")
            r = client.post("/darkroom/api/expand", data={"action": "lyrics", "text": "", "seconds": "99"})
            self.assertEqual(r.status_code, 200)                       # no words: a song about the photo
            self.assertIn("about 18 short lines", sent[1]["messages"][0]["content"])
            client.post("/darkroom/api/expand", data={"action": "lyrics", "text": "", "seconds": "20"})
            self.assertIn("about 4 short lines", sent[2]["messages"][0]["content"])   # unplanned: fewer
            # no words and no photo either: a general theme, not a question back for the photo
            self.assertIn("no photo: choose a cheerful, general theme", sent[1]["messages"][1]["content"][0]["text"])
        self.assertNotIn("lyrics", darkroom.EXPAND_TASKS)              # not the ✨ Ausbauen of the main text field
        page = (ROOT / "darkroom.html").read_text()
        self.assertIn('data-expand="lyrics"', page)
        darkroom.ARGS.expand_slot = 0

    def test_a_description_of_music_is_spelled_out_with_what_is_chosen_already(self):
        from unittest import mock
        client = darkroom.app.test_client()
        darkroom.ARGS.expand_slot, darkroom.ARGS.expand_port, darkroom.ARGS.expand_model = 4, 8004, "gemma-moe"
        self.addCleanup(setattr, darkroom.ARGS, "expand_slot", 0)
        sent = []

        def post(url, json=None, timeout=None):
            sent.append(json)
            return mock.Mock(json=lambda: {"choices": [{"message": {"content": "Sanfte Gitarre, dann Streicher."}}]})

        def ask(**form):
            return client.post("/darkroom/api/expand", data=dict(form, action="musictext"))
        with mock.patch.object(darkroom, "ensure_expander"), mock.patch.object(darkroom.requests, "post", side_effect=post):
            r = ask(kind="song", style="rock", voice="mann", text="verträumt")
            self.assertEqual(r.get_json()["text"], "Sanfte Gitarre, dann Streicher.")
            system, user = (m["content"] for m in sent[0]["messages"])
            self.assertIn("Write in German", system)
            self.assertIn("Write no lyrics", system)
            self.assertEqual([c["text"] for c in user], [
                "The genre: Rock\nThe voice: male vocals\nThe wish: verträumt"])
            self.assertEqual(ask(kind="music", style="film", text="").status_code, 200)     # the style alone
            self.assertIn("choose what fits the genre", sent[1]["messages"][1]["content"][0]["text"])
            self.assertEqual(ask(kind="sfx", text="Regen", voice="mann").status_code, 200)
            self.assertEqual(sent[2]["messages"][1]["content"][0]["text"], "The wish: Regen")
            self.assertEqual(ask(kind="sfx", text="").status_code, 400)
            self.assertEqual(ask(kind="nope", text="x").status_code, 400)
        self.assertIn('data-expand="musictext"', (ROOT / "darkroom.html").read_text())

    def test_nothing_is_deleted_by_itself_and_the_history_shows_the_newest_the_starred_and_the_running(self):
        from unittest import mock
        ids = []
        for i in range(5):
            j = darkroom.new_job({"action": "edit", "label": "Ändern", "text": str(i)})
            darkroom.update_job(j["id"], state="done", created=1000 + i)
            ids.append(j["id"])
        darkroom.update_job(ids[1], state="running")
        client = darkroom.app.test_client()
        r = client.post(f"/darkroom/api/jobs/{ids[0]}/star", json={"on": True})
        self.assertTrue(r.get_json()["star"])
        self.assertFalse(hasattr(darkroom, "prune_jobs"))
        with mock.patch.object(darkroom, "RECENT", 2):
            r = client.get("/darkroom/api/jobs")
        self.assertEqual([j["id"] for j in r.get_json()], [ids[4], ids[3], ids[1], ids[0]])   # newest 2, running, star
        self.assertEqual(r.headers["X-Darkroom-Total"], str(len(darkroom.all_jobs())))
        self.assertFalse(client.post(f"/darkroom/api/jobs/{ids[0]}/star", json={"on": False}).get_json()["star"])

    def test_deleted_jobs_lie_in_the_trash_and_come_back(self):
        import zipfile
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (64, 48), (200, 80, 40)).save(buf, "PNG")
        made = []
        for i, state in enumerate(("done", "done", "running", "queued")):
            j = darkroom.new_job({"action": "edit", "label": "Ändern", "text": str(i)}, [("input.png", buf.getvalue())])
            (darkroom.job_path(j["id"]) / "result.png").write_bytes(buf.getvalue())
            darkroom.update_job(j["id"], state=state)
            made.append(j["id"])
        while not darkroom._queue.empty():
            darkroom._queue.get_nowait()
        client = darkroom.app.test_client()

        def bulk(do, ids):
            return client.post("/darkroom/api/bulk", json={"do": do, "ids": ids})
        self.assertEqual(bulk("star", made[:2] + ["../x", "0000"]).get_json()["done"], made[:2])
        self.assertTrue(darkroom.read_job(made[0])["star"])
        # several results in one file
        z = client.get("/darkroom/api/zip?ids=" + ",".join(made))
        names = zipfile.ZipFile(io.BytesIO(z.data)).namelist()
        self.assertEqual(sorted(names), sorted(f"ändern-{i}.jpg" for i in made[:2]))          # only what is done
        self.assertEqual(client.get("/darkroom/api/zip?ids=" + made[2]).status_code, 404)
        # the running one stays, the waiting one is called off
        self.assertEqual(bulk("delete", made).get_json()["done"], [made[0], made[1], made[3]])
        self.assertEqual([j["id"] for j in darkroom.all_jobs()], [made[2]])
        self.assertIsNone(darkroom.claim(made[3]))
        trash = client.get("/darkroom/api/trash").get_json()
        self.assertEqual({j["id"] for j in trash["items"]}, {made[0], made[1], made[3]})
        self.assertGreater(trash["bytes"], 0)
        self.assertEqual(client.get("/darkroom/api/archive").get_json()["trash"], 3)
        self.assertEqual(client.get(f"/darkroom/api/trash/{made[0]}/thumb").status_code, 200)
        self.assertEqual(client.get(f"/darkroom/api/trash/{made[2]}/thumb").status_code, 404)
        self.assertEqual(client.get(f"/darkroom/api/jobs/{made[0]}/result").status_code, 404)
        # back as it was
        self.assertEqual(bulk("restore", [made[0], made[2]]).get_json()["done"], [made[0]])
        back = darkroom.read_job(made[0])
        self.assertEqual((back["state"], back["star"], back["deleted"]), ("done", True, None))
        self.assertEqual(client.get(f"/darkroom/api/jobs/{made[0]}/result").status_code, 200)
        # for good: by hand, only from the trash; and by itself after its days
        self.assertEqual(bulk("purge", [made[0], made[3]]).get_json()["done"], [made[3]])
        darkroom.empty_trash(time.time() + (darkroom.TRASH_DAYS - 1) * 86400)
        self.assertTrue((darkroom.trash_dir() / made[1]).is_dir())
        darkroom.empty_trash(time.time() + (darkroom.TRASH_DAYS + 1) * 86400)
        self.assertFalse((darkroom.trash_dir() / made[1]).exists())
        self.assertIsNotNone(darkroom.read_job(made[0]))
        # another login sees none of it, and can do nothing to it
        darkroom.update_job(made[0], user="a")
        client.delete(f"/darkroom/api/jobs/{made[0]}", headers={"X-Remote-User": "a"})
        B = {"X-Remote-User": "b"}
        self.assertEqual(client.get("/darkroom/api/trash", headers=B).get_json()["items"], [])
        for do in ("restore", "purge"):
            r = client.post("/darkroom/api/bulk", json={"do": do, "ids": [made[0]]}, headers=B)
            self.assertEqual(r.get_json()["done"], [])

    def test_the_archive_is_searched_and_filtered_on_the_server(self):
        made = {}
        for i, (action, label, text, video, created) in enumerate([
                ("animate", "Animieren", "Lächeln und mit den Flügeln schlagen", True, 2000),
                ("edit", "Ändern", "Als Fee mit Flügeln", False, 3000),
                ("edit", "Ändern", "Winterlandschaft", False, 4000),
                ("sing", "Singen lassen", "", True, 5000)]):
            j = darkroom.new_job({"action": action, "label": label, "text": text, "video": video})
            darkroom.update_job(j["id"], state="failed" if i == 2 else "done", created=created)
            (darkroom.job_path(j["id"]) / "result.png").write_bytes(b"x" * 1000)
            made[i] = j["id"]
        client = darkroom.app.test_client()

        def ids(**q):
            r = client.get("/darkroom/api/archive", query_string=q).get_json()
            return [j["id"] for j in r["items"] if j["id"] in made.values()], r
        got, r = ids(q="flügeln")
        self.assertEqual(got, [made[1], made[0]])                        # newest first
        self.assertEqual({f["id"]: f["n"] for f in r["actions"]}, {"edit": 1, "animate": 1})
        self.assertGreaterEqual(r["bytes"], 4000)
        got, r = ids(q="flügeln", action="animate")
        self.assertEqual((got, r["total"]), ([made[0]], 1))
        self.assertEqual({f["id"]: f["n"] for f in r["actions"]}, {"edit": 1, "animate": 1})   # counts under the other filters
        self.assertEqual(ids(kind="video", since=1500, until=5000)[0], [made[0]])
        self.assertEqual(ids(failed=1)[0], [made[2]])
        self.assertEqual(ids(pick=1)[0], [made[1]])                       # to go on from: done pictures, no clips
        self.assertEqual(ids(q="singen")[0], [made[3]])                   # the action's name is searched too
        got, r = ids(limit=1, offset=1, since=1500)
        self.assertEqual((got, r["total"]), ([made[2]], 4))
        self.assertEqual(client.get("/darkroom/api/archive?since=gestern").status_code, 400)
        page = (ROOT / "darkroom.html").read_text()
        self.assertIn('id="archive"', page)
        self.assertIn("X-Darkroom-Total", page)

    def test_the_expanding_model_is_stopped_also_when_an_earlier_run_started_it(self):
        from unittest import mock
        darkroom.ARGS.expand_slot, darkroom.ARGS.llmctl, darkroom.ARGS.expand_model = 4, "llmctl", "gemma-moe"
        darkroom._expand.update(started=False)
        with mock.patch.object(darkroom, "expander_state", return_value=True), \
             mock.patch.object(darkroom.subprocess, "run") as run:
            darkroom.stop_expander()
            self.assertEqual(run.call_args[0][0], ["llmctl", "stop", "4"])
        with mock.patch.object(darkroom, "expander_state", return_value=None), \
             mock.patch.object(darkroom.subprocess, "run") as run:
            darkroom.stop_expander()
            run.assert_not_called()
        darkroom.ARGS.expand_slot = 0

    def test_animate_names_a_sound_so_that_no_one_babbles_unless_the_wish_wants_a_voice(self):
        prompt = darkroom.clip_prompt({"action": "animate", "text": "Lächeln und mit den Flügeln schlagen"})
        self.assertEqual(prompt, "Lächeln und mit den Flügeln schlagen." + darkroom.SOUND)
        self.assertTrue(darkroom.clip_prompt({"action": "animate", "text": ""}).endswith("holds still." + darkroom.SOUND))
        for wish in ("Sie sagt Hallo", "She sings softly", "Er ruft seinen Hund"):
            self.assertEqual(darkroom.clip_prompt({"action": "animate", "text": wish}), wish)
        self.assertEqual(darkroom.clip_prompt({"action": "talk", "text": "Er lacht"}),
                         darkroom.ACTIONS["talk"]["prompt"] + " Er lacht.")
        self.assertEqual(darkroom.clip_prompt({"action": "animate", "text": "a red dress waves"}),
                         "a red dress waves." + darkroom.SOUND)
        # ✨ wrote the sound as its own line: not a second, generic one after it
        wings = "Der Adler schlägt mit den Flügeln.\nAudio: the rustle of flapping wings, a sharp eagle cry."
        self.assertEqual(darkroom.clip_prompt({"action": "animate", "text": wings}), wings)

    def test_a_wish_for_talk_or_sing_comes_after_the_lips_on_the_voice_instead_of_replacing_them(self):
        sing = darkroom.ACTIONS["sing"]["prompt"]
        self.assertEqual(darkroom.clip_prompt({"action": "sing", "text": "ganz gefühlvoll."}), sing + " ganz gefühlvoll.")
        talk = darkroom.clip_prompt({"action": "talk", "text": "Die Kamera fährt langsam heran"})
        self.assertTrue(talk.startswith("The person speaks the words clearly"))
        self.assertNotIn("holds still", talk)                            # the wish moves the camera
        self.assertTrue(talk.endswith(" Die Kamera fährt langsam heran."))
        gaze = darkroom.clip_prompt({"action": "talk", "text": "Sie blickt sanft direkt in die Kamera"})
        self.assertIn("holds still", gaze)                               # a look into it moves nothing
        self.assertNotIn("holds still", darkroom.clip_prompt({"action": "sing", "text": "slow zoom in"}))
        for action in ("talk", "sing"):                     # no wish: the action's own prompt, as before
            self.assertEqual(darkroom.clip_prompt({"action": action, "text": ""}), darkroom.ACTIONS[action]["prompt"])

    def test_talk_sing_and_colorize_are_spelled_out_even_from_the_photo_alone(self):
        from unittest import mock
        client = darkroom.app.test_client()
        darkroom.ARGS.expand_slot, darkroom.ARGS.expand_port, darkroom.ARGS.expand_model = 4, 8004, "gemma-moe"
        sent = []

        def post(url, json=None, timeout=None):
            sent.append(json)
            return mock.Mock(json=lambda: {"choices": [{"message": {"content": "blue sky, red coat"}}]})
        photo = lambda: (io.BytesIO(self.jpeg(64, 48)), "a.jpg")    # noqa: E731
        with mock.patch.object(darkroom, "ensure_expander"), mock.patch.object(darkroom.requests, "post", side_effect=post):
            for action in ("animate", "restyle", "expand", "pose", "talk", "sing", "colorize"):
                r = client.post("/darkroom/api/expand", data={"action": action, "text": "", "image": photo()},
                                content_type="multipart/form-data")
                self.assertEqual(r.status_code, 200, action)
                self.assertIn("There is no wish", sent[-1]["messages"][1]["content"][1]["text"])
            self.assertIn("Write in English", sent[-1]["messages"][0]["content"])     # colorize reads English only
            self.assertIn("Write in German", sent[0]["messages"][0]["content"])       # the page's language
            self.assertIn("clearly different from now", sent[1]["messages"][1]["content"][1]["text"])
            r = client.post("/darkroom/api/expand", data={"action": "art", "style": "pencil", "text": "", "image": photo()},
                            content_type="multipart/form-data")
            self.assertEqual(r.status_code, 200)
            self.assertIn("turned into a detailed pencil drawing", sent[-1]["messages"][1]["content"][1]["text"])
            r = client.post("/darkroom/api/expand", data={"action": "edit", "text": "", "image": photo()},
                            content_type="multipart/form-data")
            self.assertEqual(r.status_code, 400)                                       # edit still wants words
            r = client.post("/darkroom/api/expand", data={"action": "talk", "text": ""})
            self.assertEqual(r.status_code, 400)                                       # nothing to go on at all
        actions = {a["id"]: a for a in client.get("/darkroom/api/actions").get_json()["actions"]}
        self.assertTrue(actions["talk"]["expand"] and actions["talk"]["expand_empty"])
        self.assertFalse(actions["edit"]["expand_empty"])
        darkroom.ARGS.expand_slot = 0

    def test_the_words_to_say_are_suggested_and_fit_the_voice(self):
        from unittest import mock
        client = darkroom.app.test_client()
        darkroom.ARGS.expand_slot, darkroom.ARGS.expand_port, darkroom.ARGS.expand_model = 4, 8004, "gemma-moe"
        sent, answer = [], ["Alles Liebe zum Geburtstag, liebe Oma! " * 6]

        def post(url, json=None, timeout=None):
            sent.append(json)
            return mock.Mock(json=lambda: {"choices": [{"message": {"content": answer[0]}}]})
        with mock.patch.object(darkroom, "ensure_expander"), mock.patch.object(darkroom.requests, "post", side_effect=post):
            r = client.post("/darkroom/api/expand", data={"action": "speech", "text": "Oma, Geburtstag",
                                                           "image": (io.BytesIO(self.jpeg(64, 48)), "a.jpg")},
                            content_type="multipart/form-data")
            out = r.get_json()["text"]
            self.assertLessEqual(len(out), darkroom.SPEAK_MAX)
            self.assertTrue(out.endswith("Oma!"))                    # cut where a sentence ends
            self.assertIn(f"at most {darkroom.SPEAK_MAX} characters", sent[0]["messages"][0]["content"])
            self.assertEqual(sent[0]["messages"][1]["content"][1]["text"], "The wish: Oma, Geburtstag")
            answer[0] = "ein langer Satz ohne jedes Ende " * 8
            out = client.post("/darkroom/api/expand", data={"action": "speech", "text": ""}).get_json()["text"]
            self.assertTrue(out.endswith("…") and len(out) <= darkroom.SPEAK_MAX)   # else cut at a word
        page = (ROOT / "darkroom.html").read_text()
        self.assertIn('data-expand="speech"', page)
        darkroom.ARGS.expand_slot = 0

    def test_animate_and_editing_further_can_spell_a_wish_out(self):
        self.assertIn("animate", darkroom.EXPAND_TASKS)
        page = (ROOT / "darkroom.html").read_text()
        cont = page[page.index("function continueWith()"):]
        self.assertIn('$("text").value = ""', cont[:cont.index("\n}\n")])   # the wish was for the step before
        self.assertIn("interactive-widget=resizes-content", page)   # Android: the start button over the keyboard
        self.assertIn("typing() && d > 120", page)       # iOS: lifted for a keyboard, not for the address bar

    def test_a_job_keeps_what_nochmal_fills_the_form_with(self):
        from unittest import mock
        from PIL import Image
        client = darkroom.app.test_client()
        buf = io.BytesIO()
        m = Image.new("RGBA", (64, 64), (0, 0, 0, 255))
        m.paste((0, 0, 0, 0), (16, 16, 48, 48))                       # the marked spot: transparent
        m.save(buf, "PNG")
        r = self.post(action="paint", text="eine rote Jacke", keep="1", quality="best", n="2",
                      image=self.jpeg(64, 64), mask=buf.getvalue())
        self.assertEqual(r.status_code, 200, r.get_json())
        job = darkroom.read_job(r.get_json()[0]["id"])
        self.assertEqual((job["keep"], job["variants"], job["quality"]), (True, 2, "best"))
        m = client.get(f"/darkroom/api/jobs/{job['id']}/mask")
        self.assertEqual((m.status_code, m.mimetype), (200, "image/png"))
        self.assertEqual(client.get(f"/darkroom/api/jobs/{job['id']}/audio").status_code, 404)
        r = self.post(action="edit", text="x", model="flux2-klein-9b", image=self.jpeg(64, 64))
        self.assertEqual(darkroom.read_job(r.get_json()[0]["id"])["choice"], "flux2-klein-9b")
        with mock.patch.object(darkroom, "voice", return_value=(b"RIFFwav", 20.0)):
            r = self.post(action="sing", text="", image=self.jpeg(64, 64), audio=b"ID3song", lyrics="[Verse]\nla la",
                          song_style="rock", song_voice="kind", song_seconds="20")
        job = darkroom.read_job(r.get_json()[0]["id"])
        self.assertEqual(job["song"], {"lyrics": "[Verse]\nla la", "style": "rock", "voice": "kind", "seconds": 20})
        a = client.get(f"/darkroom/api/jobs/{job['id']}/audio")
        self.assertEqual((a.mimetype, a.data), ("audio/mpeg", b"ID3song"))       # the song as it came
        plain, unc = next(iter(darkroom.UNCENSORED.items()))
        old = darkroom.new_job({"action": "edit", "label": "x", "text": "", "model": unc})
        self.assertEqual(darkroom.public(old)["choice"], plain)                   # from before: as offered
        page = (ROOT / "darkroom.html").read_text()
        again = page[page.index("async function runAgain()"):]
        again = again[:again.index("\n}\n")]
        for part in ('fetchBlob("input")', 'fetchBlob("mask")', 'fetchBlob("audio")', "setUnc(", "job.song.lyrics"):
            self.assertIn(part, again)
        self.assertIn('$("vAgain").onclick = runAgain', page)

    def test_closing_the_viewer_stops_a_playing_clip(self):
        page = (ROOT / "darkroom.html").read_text()
        close = page[page.index("function closeViewer()"):]
        close = close[:close.index("\n}\n")]
        self.assertIn(".pause()", close)               # hidden, it would loop on with its sound
        self.assertIn('$("stage").innerHTML = ""', close)

    def test_entering_the_text_field_warms_the_expanding_model_in_the_background(self):
        from unittest import mock
        client = darkroom.app.test_client()
        darkroom.ARGS.expand_slot = 0
        self.assertEqual(client.post("/darkroom/api/expand/warm").status_code, 501)
        darkroom.ARGS.expand_slot = 4
        started = threading.Event()
        with mock.patch.object(darkroom, "ensure_expander", side_effect=started.set), \
                mock.patch.object(darkroom, "expander_state", return_value=None):
            r = client.post("/darkroom/api/expand/warm")
            self.assertEqual((r.status_code, r.get_json()["up"]), (202, False))
            self.assertTrue(started.wait(5))
        with mock.patch.object(darkroom, "ensure_expander", side_effect=darkroom.Refused("Nur 10 GiB")), \
                mock.patch.object(darkroom, "expander_state", return_value=None):
            self.assertEqual(client.post("/darkroom/api/expand/warm").status_code, 202)   # quietly
        for _ in range(50):
            if not darkroom._expand["warming"]:
                break
            time.sleep(0.05)
        # running already: nothing started, and the page is told so (no "starting" notice)
        with mock.patch.object(darkroom, "ensure_expander") as ensure, \
                mock.patch.object(darkroom, "expander_state", return_value=True):
            r = client.post("/darkroom/api/expand/warm")
        self.assertEqual((r.get_json()["up"], ensure.called), (True, False))
        for _ in range(50):
            if not darkroom._expand["warming"]:
                break
            time.sleep(0.05)
        self.assertFalse(darkroom._expand["warming"])
        darkroom.ARGS.expand_slot = 0

    def test_a_typed_text_is_spoken_in_the_chosen_voice_for_talk(self):
        from unittest import mock
        client = darkroom.app.test_client()
        self.assertEqual(client.post("/darkroom/api/speak", json={"text": "  "}).status_code, 400)
        r = client.post("/darkroom/api/speak", json={"text": "x" * (darkroom.SPEAK_MAX + 1)}, headers={"X-Darkroom-Lang": "en"})
        self.assertEqual((r.status_code, r.get_json()["error"]), (400, "At most 150 characters – no more fit into 10 seconds"))
        reply = mock.Mock(status_code=200, content=b"RIFFwav")
        with mock.patch.object(darkroom.requests, "post", return_value=reply) as post:
            r = client.post("/darkroom/api/speak", json={"text": " Hallo Oma! ", "voice": "mann"})
        self.assertEqual((r.status_code, r.mimetype, r.data), (200, "audio/wav", b"RIFFwav"))
        self.assertEqual(post.call_args.args[0], "http://api/v1/audio/speech")
        self.assertEqual(post.call_args.kwargs["json"], {"input": "Hallo Oma!", "voice": "mann", "language": "de"})
        with mock.patch.object(darkroom.requests, "post", return_value=reply) as post:
            r = client.post("/darkroom/api/speak", data={"text": "Hallo", "voice": "@ref",
                                                         "reference": (io.BytesIO(b"REC"), "stimme.webm")})
        self.assertEqual(post.call_args.kwargs["json"], {"input": "Hallo", "language": "de", "reference_audio": "UkVD"})
        with mock.patch.object(darkroom.requests, "post", return_value=reply) as post:
            r = client.post("/darkroom/api/speak", data={"text": "Hallo", "voice": "describe", "description": " alter Mann "})
        self.assertEqual(post.call_args.kwargs["json"], {"input": "Hallo", "language": "de", "voice_description": "alter Mann"})
        r = client.post("/darkroom/api/speak", data={"text": "Hallo", "voice": "describe", "description": ""})
        self.assertEqual(r.get_json()["error"], "Bitte erst die Stimme beschreiben")
        r = client.post("/darkroom/api/speak", data={"text": "Hallo", "description": "x" * 201})
        self.assertEqual(r.status_code, 400)
        # a description goes to VoiceDesign in English, translated once and then kept
        darkroom.ARGS.expand_slot, darkroom.ARGS.expand_port = 4, 8004
        said = mock.Mock(json=lambda: {"choices": [{"message": {"content": '"An elderly man with a deep voice."'}}]})
        try:
            with mock.patch.object(darkroom, "ensure_expander"), \
                    mock.patch.object(darkroom.requests, "post", return_value=said) as ask:
                self.assertEqual(darkroom.voice_in_english("Alter Mann,  tiefe Stimme"), "An elderly man with a deep voice.")
                self.assertEqual(darkroom.voice_in_english("alter mann, tiefe stimme"), "An elderly man with a deep voice.")
            self.assertEqual(ask.call_count, 1)
            self.assertEqual(ask.call_args.kwargs["json"]["temperature"], 0)
            with mock.patch.object(darkroom, "ensure_expander", side_effect=darkroom.Refused("busy")):
                self.assertEqual(darkroom.voice_in_english("Oma"), "Oma")      # without the model: as it is
        finally:
            darkroom.ARGS.expand_slot = 0
        page = (ROOT / "darkroom.html").read_text()
        for word in ('id="speakDescribe"', '"@ref"', 'body.append("reference", S.cloneRef.blob', 'id="cloneOpen"',
                     '$("cloneOpen").onclick = cloneOpen'):         # after a recording, the way to its voice
            self.assertIn(word, page)
        bad = mock.Mock(status_code=400, json=lambda: {"error": {"message": "no voice 'nix'"}})
        with mock.patch.object(darkroom.requests, "post", return_value=bad):
            r = client.post("/darkroom/api/speak", json={"text": "Hallo", "voice": "nix"})
        self.assertEqual((r.status_code, r.get_json()["error"]), (502, "Das Sprechen hat nicht geklappt: no voice 'nix'"))

    def test_removal_with_a_marking_changes_only_the_marked_spot(self):
        from unittest import mock
        from PIL import Image, ImageChops, ImageDraw
        photo = Image.new("RGB", (1600, 1200), (90, 120, 90))
        d = ImageDraw.Draw(photo)
        d.rectangle((900, 500, 1000, 700), fill=(200, 30, 30))         # what goes
        d.rectangle((1200, 500, 1300, 700), fill=(200, 30, 30))        # another one of its kind
        buf = io.BytesIO()
        photo.save(buf, "PNG")
        mask = Image.new("RGBA", (800, 600), (0, 0, 0, 255))           # at the page's own scale, a little short of the edge
        ImageDraw.Draw(mask).rectangle((455, 255, 495, 345), fill=(0, 0, 0, 0))
        mbuf = io.BytesIO()
        mask.save(mbuf, "PNG")
        job = self.post(action="remove", text="den Kasten", image=buf.getvalue(), mask=mbuf.getvalue()).get_json()[0]
        self.assertTrue(job["marked"])
        self.assertEqual(job["input_size"], [1600, 1200])              # not brought down to what the model likes
        sent = []

        def post(url, data=None, files=None, timeout=None, **kw):
            sent.append((data, files))
            im = Image.open(io.BytesIO(files[0][1][1]))                # the model empties the picture and shifts it a little
            out = io.BytesIO()
            Image.new("RGB", im.size, (96, 126, 96)).save(out, "PNG")
            r = mock.Mock(status_code=200)
            r.json.return_value = {"data": [{"b64_json": base64.b64encode(out.getvalue()).decode()}], "seed": 7}
            return r
        with mock.patch.object(darkroom.requests, "post", post):
            darkroom.run_job(job["id"])
        done = darkroom.read_job(job["id"])
        self.assertEqual((done["state"], done["error"] if "error" in done else None), ("done", None))
        self.assertEqual([k for k, _ in sent[0][1]], ["image[]"])       # no mask: an instruction edit
        self.assertIn("den Kasten", sent[0][0]["prompt"])
        got = Image.open(darkroom.job_path(job["id"]) / "result.png").convert("RGB")
        self.assertEqual(got.size, (1600, 1200))
        for at in ((950, 600), (902, 502), (998, 698)):                 # gone to its edges
            self.assertLess(got.getpixel(at)[0], 110, at)
        self.assertGreater(got.getpixel((1250, 600))[0], 180)           # the other one stays
        far = ImageChops.difference(got, photo).crop((0, 0, 700, 1200))
        self.assertLess(max(v for _, v in far.getextrema()), 8)         # and the rest is the photo (as JPEG)
        # without a marking as before: the whole photo, at the model's size
        job = self.post(action="remove", text="den Kasten", image=buf.getvalue()).get_json()[0]
        self.assertNotIn("marked", job)
        self.assertLess(job["input_size"][0], 1300)
        # the thing is to be named, marked or not
        self.assertEqual(self.post(action="remove", image=buf.getvalue(), mask=mbuf.getvalue()).status_code, 400)

    def test_find_flaws_takes_edits_but_not_cut_outs(self):
        for action, png, ok in (("edit", False, True), ("background", True, False)):
            j = darkroom.new_job({"action": action, "label": "x", "text": "t", "png": png})
            (darkroom.job_path(j["id"]) / "result.png").write_bytes(b"x")
            darkroom.update_job(j["id"], state="done")
            r = darkroom.app.test_client().post("/darkroom/api/jobs", data={"action": "check", "from": j["id"]})
            self.assertEqual(r.status_code == 200, ok, r.get_json())
        while not darkroom._queue.empty():
            darkroom._queue.get_nowait()

    def test_a_restart_takes_the_waiting_jobs_over(self):
        from unittest import mock
        made = [darkroom.new_job({"action": "edit", "label": str(i), "text": "t"})["id"] for i in range(5)]
        for n, i in enumerate(made):
            darkroom.update_job(i, created=100 + n)
        darkroom.update_job(made[0], state="done")
        darkroom.update_job(made[1], state="running", started=1, phase="x")
        darkroom.update_job(made[3], state="running", started=1, restarted=True)      # brought it down twice
        darkroom.update_job(made[4], state="running", started=1, phase="Wird abgebrochen …")

        def drain():
            out = []
            while not darkroom._queue.empty():
                out.append(darkroom._queue.get_nowait())
            return out
        drain()
        try:
            darkroom.resume_jobs()
            self.assertEqual(drain(), [made[1], made[2]])              # in their order, the one that ran first
            states = [darkroom.read_job(i) for i in made]
            self.assertEqual([j["state"] for j in states], ["done", "queued", "queued", "failed", "failed"])
            self.assertIsNone(states[1]["started"])
            self.assertTrue(states[4]["cancelled"])
            # ComfyUI not up yet: it waits and says so, then runs
            ups = iter([(True, False), (False, False), (True, True)])
            with mock.patch.object(darkroom, "api_status", lambda: next(ups)):
                darkroom.await_comfy(made[2], pause=0)
            self.assertEqual(darkroom.read_job(made[2])["phase"], darkroom.WAITS)
            self.assertIsNone(darkroom.claim(made[2])["phase"])
            # cancelled while it waits: no longer waited for
            darkroom.update_job(made[1], state="failed", cancelled=True)
            with mock.patch.object(darkroom, "api_status", lambda: (False, False)):
                darkroom.await_comfy(made[1], pause=0)
        finally:
            drain()
            darkroom._resumed.clear()

    def test_a_recipe_is_a_job_per_step_each_on_the_one_before(self):
        from unittest import mock
        jobs = self.post(action="recipe-old", quality="best", image=self.jpeg(640, 480)).get_json()
        while not darkroom._queue.empty():
            darkroom._queue.get_nowait()
        self.assertEqual([j["action"] for j in jobs], ["restore", "colorize", "upscale"])
        self.assertEqual([j["step"] for j in jobs], [1, 2, 3])
        self.assertEqual(len({j["chain"] for j in jobs}), 1)
        self.assertEqual([j["after"] for j in jobs], [None, jobs[0]["id"], jobs[1]["id"]])
        self.assertEqual(jobs[1]["model"], "qwen-image-21-colorize")                 # best for every step
        self.assertIsNotNone(darkroom.input_file(darkroom.job_path(jobs[0]["id"])))
        self.assertIsNone(darkroom.input_file(darkroom.job_path(jobs[1]["id"])))
        # the step before done: its result becomes the picture, brought to the step's size
        (darkroom.job_path(jobs[0]["id"]) / "result.png").write_bytes(self.jpeg(2000, 1500))
        darkroom.update_job(jobs[0]["id"], state="done")
        darkroom.take_step_input(darkroom.read_job(jobs[1]["id"]), darkroom.job_path(jobs[1]["id"]))
        self.assertIsNotNone(darkroom.input_file(darkroom.job_path(jobs[1]["id"])))
        self.assertEqual(darkroom.read_job(jobs[1]["id"])["input_size"], [2000, 1500])       # colorize: up to 2048
        # the step before failed or cancelled: this one does not run
        darkroom.update_job(jobs[1]["id"], state="failed")
        with self.assertRaises(RuntimeError):
            darkroom.take_step_input(darkroom.read_job(jobs[2]["id"]), darkroom.job_path(jobs[2]["id"]))
        darkroom.update_job(jobs[1]["id"], cancelled=True)
        with self.assertRaises(darkroom.Cancelled):
            darkroom.take_step_input(darkroom.read_job(jobs[2]["id"]), darkroom.job_path(jobs[2]["id"]))
        # a push only at the end
        with mock.patch.object(darkroom, "webpush", mock.Mock()), \
             mock.patch.object(darkroom, "subscriptions", return_value=[]) as subs:
            darkroom.update_job(jobs[0]["id"], state="done")
            darkroom.notify(jobs[0]["id"])
            subs.assert_not_called()
        with mock.patch.object(darkroom.requests, "get", side_effect=darkroom.requests.ConnectionError):
            acts = {a["id"]: a for a in darkroom.app.test_client().get("/darkroom/api/actions").get_json()["actions"]}
        self.assertEqual(acts["recipe-alive"]["steps"], ["restore", "colorize", "animate"])
        self.assertTrue(acts["recipe-alive"]["video"])

    def test_a_submit_sent_twice_makes_one_job(self):
        import threading
        client = darkroom.app.test_client()
        post = lambda name, out: out.append(client.post(
            "/darkroom/api/jobs", data={"action": "edit", "text": "x", "image": (io.BytesIO(self.jpeg(64, 64)), "a.jpg")},
            headers={"X-Darkroom-Request": name} if name else {}, content_type="multipart/form-data"))
        before = len(darkroom.all_jobs())
        out = []
        ts = [threading.Thread(target=post, args=("one", out)) for _ in range(3)]   # at once, as a resend comes
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        post("one", out)                                                            # and later
        self.assertEqual({r.status_code for r in out}, {200})
        self.assertEqual(len({r.get_json()[0]["id"] for r in out}), 1)
        self.assertEqual(len(darkroom.all_jobs()), before + 1)
        post("two", out); post(None, out); post(None, out)                         # another submit, or no name: new jobs
        self.assertEqual(len(darkroom.all_jobs()), before + 4)
        while not darkroom._queue.empty():
            darkroom._queue.get_nowait()

    def test_each_login_has_its_own_history_templates_and_pushes(self):
        from unittest import mock
        client = darkroom.app.test_client()
        A, B = {"X-Remote-User": "anna"}, {"X-Remote-User": "ben"}
        r = client.post("/darkroom/api/jobs", data={"action": "edit", "text": "x", "image": (io.BytesIO(self.jpeg(64, 64)), "a.jpg")},
                        headers=A, content_type="multipart/form-data")
        jid = r.get_json()[0]["id"]
        while not darkroom._queue.empty():
            darkroom._queue.get_nowait()
        old = darkroom.new_job({"action": "edit", "label": "x", "text": "from before"})            # no user: shared
        self.assertEqual(darkroom.read_job(jid)["user"], "anna")
        ids = lambda h: {j["id"] for j in client.get("/darkroom/api/jobs", headers=h).get_json()}
        self.assertEqual(ids(A), {jid, old["id"]})
        self.assertEqual(ids(B), {old["id"]})
        self.assertEqual(ids({}), {jid, old["id"]})                        # the page without a login sees all
        for path in (f"/darkroom/api/jobs/{jid}", f"/darkroom/api/jobs/{jid}/input"):
            self.assertEqual(client.get(path, headers=B).status_code, 404)
            self.assertEqual(client.get(path, headers=A).status_code, 200)
        self.assertEqual(client.delete(f"/darkroom/api/jobs/{jid}", headers=B).status_code, 404)
        self.assertEqual(client.post(f"/darkroom/api/jobs/{jid}/star", headers=B, json={"on": True}).status_code, 404)
        (darkroom.job_path(jid) / "result.png").write_bytes(self.jpeg(64, 64)); darkroom.update_job(jid, state="done")
        r = client.post("/darkroom/api/jobs", data={"action": "upscale", "from": jid}, headers=B)
        self.assertEqual(r.status_code, 400)                              # not another login's picture either
        # templates
        client.post("/darkroom/api/prompts", json={"title": "Annas", "action": "edit", "text": "x"}, headers=A)
        own = lambda h: [p["title"] for p in client.get("/darkroom/api/prompts", headers=h).get_json()["prompts"] if p.get("own")]
        self.assertEqual((own(A), own(B), own({})), (["Annas"], [], ["Annas"]))
        pid = next(p["id"] for p in darkroom.own_prompts())
        self.assertEqual(client.delete(f"/darkroom/api/prompts/{pid}", headers=B).status_code, 404)
        # pushes: anna's job to anna's devices and the shared ones, not to ben's
        subs = [{"id": "a", "user": "anna", "subscription": {}}, {"id": "b", "user": "ben", "subscription": {}},
                {"id": "c", "subscription": {}}]
        sent = []
        darkroom.update_job(jid, state="done", started=1, finished=2)
        with mock.patch.object(darkroom, "webpush", mock.Mock(send=lambda sub, payload, key: sent.append(sub) or 201)), \
             mock.patch.object(darkroom, "subscriptions", return_value=subs), \
             mock.patch.object(darkroom, "push_key", return_value="k"), \
             mock.patch.object(darkroom.threading, "Thread", side_effect=lambda target, daemon: mock.Mock(start=target)):
            darkroom.notify(jid)
        self.assertEqual(len(sent), 2)

    def test_photos_shared_from_the_gallery_wait_in_the_inbox(self):
        client = darkroom.app.test_client()
        share = client.get("/darkroom/manifest.webmanifest").get_json()["share_target"]
        self.assertEqual((share["action"], share["params"]["files"][0]["name"]), ("/darkroom/share", "image"))
        r = client.post("/darkroom/share", content_type="multipart/form-data", data={"image": [
            (io.BytesIO(self.jpeg(64, 48)), "a.jpg"), (io.BytesIO(b"not a picture"), "b.jpg"), (io.BytesIO(self.jpeg(32, 32)), "c.jpg")]})
        self.assertEqual(r.status_code, 303)
        ids = r.headers["Location"].split("#share=")[1].split(",")
        self.assertEqual(len(ids), 2)                                     # the one that is no picture left out
        got = client.get(f"/darkroom/api/inbox/{ids[0]}")
        self.assertEqual((got.status_code, got.mimetype), (200, "image/jpeg"))
        self.assertEqual(client.get("/darkroom/api/inbox/../jobs").status_code, 404)
        self.assertEqual(client.post("/darkroom/share", data={}).headers["Location"], "/darkroom")

    def test_the_marked_spot_is_shown_to_the_model_in_red(self):
        from PIL import Image
        photo = io.BytesIO(); Image.new("RGB", (100, 100), (128, 128, 128)).save(photo, "PNG")
        mask = Image.new("RGBA", (100, 100), (0, 0, 0, 255))
        for x in range(50):
            for y in range(100):
                mask.putpixel((x, y), (0, 0, 0, 0))                      # the left half marked
        m = io.BytesIO(); mask.save(m, "PNG")
        im = Image.open(io.BytesIO(darkroom.marked(photo.getvalue(), m.getvalue()))).convert("RGB")
        left, right = im.getpixel((10, 50)), im.getpixel((90, 50))
        self.assertGreater(left[0] - left[1], 60)
        self.assertLess(abs(right[0] - right[1]), 8)

    def test_a_waiting_job_is_crossed_out_and_not_run(self):
        from unittest import mock
        jid = self.post(action="edit", text="x", image=self.jpeg(64, 64)).get_json()[0]["id"]
        r = darkroom.app.test_client().post(f"/darkroom/api/jobs/{jid}/cancel")
        self.assertEqual(r.status_code, 200)
        with mock.patch.object(darkroom.requests, "post") as post:
            darkroom.run_job(jid)
        post.assert_not_called()
        job = darkroom.read_job(jid)
        self.assertEqual((job["state"], job["error"], job["cancelled"]), ("failed", "Abgebrochen", True))
        self.assertEqual(darkroom.app.test_client().post(f"/darkroom/api/jobs/{jid}/cancel").status_code, 409)

    def test_a_running_job_interrupts_comfyui_and_ends_as_cancelled(self):
        from unittest import mock
        jid = self.post(action="edit", text="x", image=self.jpeg(64, 64)).get_json()[0]["id"]
        client = darkroom.app.test_client()
        calls = []

        def post(url, **kw):
            calls.append(url)
            if url.endswith("/v1/images/edits"):
                # the user cancels while ComfyUI works; the interrupted workflow fails
                self.assertEqual(client.post(f"/darkroom/api/jobs/{jid}/cancel").status_code, 200)
                return mock.Mock(status_code=500, json=lambda: {"error": {"message": "ComfyUI failed: see its log"}})
            return mock.Mock(status_code=200)
        with mock.patch.object(darkroom.requests, "post", side_effect=post), \
                mock.patch.object(darkroom, "notify") as notify:
            darkroom.run_job(jid)
        self.assertEqual(calls[1], "http://comfy/interrupt")
        job = darkroom.read_job(jid)
        self.assertEqual((job["state"], job["error"], job.get("cancelled")), ("failed", "Abgebrochen", True))
        self.assertNotIn(jid, darkroom._cancel)
        notify.assert_called_once_with(jid)

    def test_a_repair_stops_between_its_runs_when_cancelled(self):
        from unittest import mock
        job = darkroom.new_job({"action": "repair", "label": "Repariert", "model": "m", "base": "",
                             "boxes": [[0, 0, 4, 4, "a"], [200, 200, 204, 204, "b"]]},
                            [("input.png", self.png(256, 256))])
        while not darkroom._queue.empty():
            darkroom._queue.get_nowait()
        png = base64.b64encode(self.png(256, 256)).decode()

        def post(url, **kw):
            darkroom._cancel.add(job["id"])            # cancelled during the first run, which still ends
            return mock.Mock(status_code=200, json=lambda: {"data": [{"b64_json": png}], "seed": 1})
        with mock.patch.object(darkroom.requests, "post", side_effect=post) as p, mock.patch.object(darkroom, "notify"):
            darkroom.run_job(job["id"])
        self.assertEqual(p.call_count, 1)
        self.assertTrue(darkroom.read_job(job["id"])["cancelled"])

    def png(self, w, h):
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (w, h)).save(buf, "PNG")
        return buf.getvalue()

    def test_a_push_subscription_is_kept_once_and_removed(self):
        if darkroom.webpush is None:
            self.skipTest("no cryptography")
        client = darkroom.app.test_client()
        info = client.get("/darkroom/api/push").get_json()
        self.assertTrue(info["available"])
        self.assertEqual(len(darkroom.webpush.unb64u(info["key"])), 65)
        self.assertEqual(info["key"], client.get("/darkroom/api/push").get_json()["key"])    # kept, not made anew
        sub = {"endpoint": "https://push.example/abc", "keys": {"p256dh": "x", "auth": "y"}}
        sid = client.post("/darkroom/api/push", json={"subscription": sub}).get_json()["id"]
        self.assertEqual(client.post("/darkroom/api/push", json={"subscription": sub}).get_json()["id"], sid)
        self.assertEqual(len(darkroom.subscriptions()), 1)
        bad = dict(sub, endpoint="http://push.example/abc")
        self.assertEqual(client.post("/darkroom/api/push", json={"subscription": bad}).status_code, 400)
        client.delete(f"/darkroom/api/push/{sid}")
        self.assertEqual(darkroom.subscriptions(), [])
        sw = client.get("/darkroom/sw.js")
        self.assertEqual(sw.headers["Service-Worker-Allowed"], "/darkroom")

    def test_a_finished_job_is_pushed_but_not_to_a_page_being_looked_at(self):
        if darkroom.webpush is None:
            self.skipTest("no cryptography")
        from unittest import mock
        darkroom.write_subscriptions([{"id": "a", "subscription": {"endpoint": "https://p/a"}},
                                   {"id": "b", "subscription": {"endpoint": "https://p/b"}},
                                   {"id": "c", "subscription": {"endpoint": "https://p/c"}}])
        job = darkroom.new_job({"action": "edit", "label": "Ändern", "text": "Lass ihn lächeln"})
        darkroom.update_job(job["id"], state="done", started=100.0, finished=162.0)
        darkroom.app.test_client().get("/darkroom/api/prompts", headers={"X-Darkroom-Device": "b"})
        sent = []

        class Now:                              # run the sender's thread at once
            def __init__(self, target, daemon):
                self.target = target

            def start(self):
                self.target()
        with mock.patch.object(darkroom.webpush, "send",
                               side_effect=lambda sub, payload, key: sent.append((sub["endpoint"], json.loads(payload)))
                               or (410 if sub["endpoint"].endswith("c") else 201)), \
                mock.patch.object(darkroom.threading, "Thread", Now):
            darkroom.notify(job["id"])
        self.assertEqual([e for e, _ in sent], ["https://p/a", "https://p/c"])
        self.assertEqual(sent[0][1]["title"], "Fertig: Ändern · 62 s")
        self.assertEqual(sent[0][1]["url"], f"/darkroom#job={job['id']}")
        self.assertEqual([s["id"] for s in darkroom.subscriptions()], ["a", "b"])    # c is gone: 410
        darkroom._seen.clear()
        darkroom.update_job(job["id"], cancelled=True)
        with mock.patch.object(darkroom.webpush, "send") as send:
            darkroom.notify(job["id"])
        send.assert_not_called()

    def test_a_placeholder_left_standing_counts_with_its_words(self):
        _, form, _ = self.sent(action="edit", text="Lass [die Person] lächeln.")
        self.assertEqual(form["prompt"], "Lass die Person lächeln.")

    def done_picture(self, action="generate", text="a cat on a sofa"):
        """A finished job with a picture, as Fehler suchen starts from."""
        from PIL import Image
        job = darkroom.new_job({"action": action, "label": "Erzeugt", "text": text, "png": False})
        while not darkroom._queue.empty():
            darkroom._queue.get_nowait()
        Image.new("RGB", (400, 300)).save(darkroom.job_path(job["id"]) / "result.png")
        darkroom.update_job(job["id"], state="done", result_size=[400, 300])
        return job["id"]

    def test_boxes_whose_crops_meet_go_in_one_run(self):
        boxes = [[10, 10, 30, 30, "a"], [40, 40, 60, 60, "b"], [500, 500, 520, 520, "c"]]
        groups = darkroom.crop_groups(boxes)
        self.assertEqual(sorted(len(g) for g in groups), [1, 2])
        self.assertEqual(darkroom.repair_prompt("A cat on a sofa.", boxes[:2] + [[0, 0, 1, 1, "a."]]),
                         "A cat on a sofa. a; b")

    def test_a_check_asks_the_vision_model_and_stops_what_it_started(self):
        from unittest import mock
        jid = self.done_picture()
        check = self.post(action="check", **{"from": jid}).get_json()[0]
        self.assertEqual((check["action"], check["text"]), ("check", "a cat on a sofa"))
        states = iter(["down", "up", "up", "down"])
        def get(url, **kw):
            r = mock.Mock(status_code=200)
            r.json.return_value = {"vision": {"state": next(states), "controllable": True, "message": ""}}
            return r
        def post(url, **kw):
            r = mock.Mock(status_code=200)
            r.json.return_value = ({"size": [400, 300], "artifacts": [{"id": 1, "what": "hand", "fix": "a hand",
                                                                       "box": [1, 2, 3, 4]}], "remarks": []}
                                   if url.endswith("/check") else {"state": "starting"})
            return r
        with mock.patch.object(darkroom.requests, "get", side_effect=get), \
                mock.patch.object(darkroom.requests, "post", side_effect=post) as p, mock.patch.object(darkroom.time, "sleep"):
            darkroom.run_job(check["id"])
        job = darkroom.read_job(check["id"])
        self.assertEqual(job["state"], "done", job.get("error"))
        self.assertEqual(job["artifacts"][0]["what"], "hand")
        sent = [(c.args[0].rsplit("/", 1)[1], (c.kwargs.get("json") or {}).get("action")) for c in p.call_args_list]
        self.assertEqual(sent, [("vision", "start"), ("check", None), ("vision", "stop")])

    def test_a_check_without_a_vision_slot_says_how_to_get_one(self):
        from unittest import mock
        check = self.post(action="check", **{"from": self.done_picture()}).get_json()[0]
        r = mock.Mock(status_code=200)
        r.json.return_value = {"vision": {"state": "down", "controllable": False, "message": ""}}
        with mock.patch.object(darkroom.requests, "get", return_value=r):
            darkroom.run_job(check["id"])
        self.assertIn("neu starten", darkroom.read_job(check["id"])["error"])

    def test_repair_runs_each_group_on_the_last_result(self):
        from unittest import mock
        from PIL import Image
        cid = self.done_picture("check")
        darkroom.update_job(cid, base="a cat on a sofa", artifacts=[])
        self.assertEqual(self.post(action="repair", **{"from": self.done_picture()}, boxes="[[1,1,2,2,\"x\"]]").status_code, 400)
        boxes = [[10, 10, 30, 30, "a paw"], [300, 200, 320, 220, "an ear"]]
        job = self.post(action="repair", **{"from": cid}, boxes=json.dumps(boxes)).get_json()[0]
        self.assertEqual((job["model"], job["base"]), ("qwen-image-21-inpaint-crop-turbo", "a cat on a sofa"))
        buf = io.BytesIO(); Image.new("RGB", (400, 300)).save(buf, "PNG")
        reply = mock.Mock(status_code=200)
        reply.json.return_value = {"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}], "seed": 1}
        with mock.patch.object(darkroom.requests, "post", return_value=reply) as p:
            darkroom.run_job(job["id"])
        self.assertEqual(darkroom.read_job(job["id"])["state"], "done")
        prompts = sorted(c.kwargs["data"]["prompt"] for c in p.call_args_list)
        self.assertEqual(prompts, ["a cat on a sofa. a paw", "a cat on a sofa. an ear"])

    def test_every_action_has_its_group(self):
        ids = [i for _, group in darkroom.GROUPS for i in group]
        self.assertEqual(sorted(ids), sorted(list(darkroom.ACTIONS) + list(darkroom.RECIPES)))
        for r in darkroom.RECIPES.values():                     # a recipe is made of actions
            self.assertTrue(set(r["steps"]) <= set(darkroom.ACTIONS))

    def test_pose_and_restyle_take_the_users_words(self):
        _, form, _ = self.sent(action="pose", text="a dancer on a stage")
        self.assertEqual((form["model"], form["prompt"]), ("z-image-turbo-pose-control", "a dancer on a stage"))
        self.assertEqual(self.sent(action="restyle", text="x", quality="best")[1]["model"], "qwen-image-21-depth-control")
        self.assertEqual(self.post(action="pose", image=self.jpeg(64, 64)).status_code, 400)

    def test_an_english_page_gets_english(self):
        client, en = darkroom.app.test_client(), {"X-Darkroom-Lang": "en"}
        from unittest import mock
        with mock.patch.object(darkroom.requests, "get", side_effect=darkroom.requests.ConnectionError):
            got = client.get("/darkroom/api/actions", headers=en).get_json()
            de = client.get("/darkroom/api/actions").get_json()
        acts = {a["id"]: a for a in got["actions"]}
        self.assertEqual((acts["colorize"]["label"], acts["remove"]["label"]), ("Colorize", "Erase"))
        self.assertEqual(acts["paint"]["short_hint"][0], 2)
        self.assertEqual(got["groups"][0], "Enhance")
        self.assertIn(["anime", "Anime"], got["styles"])
        self.assertEqual(de["actions"][0]["label"], "Kolorieren")
        # every German text the actions show has its English
        for a in darkroom.ACTIONS.values():
            for k in ("label", "hint", "text_label", "text_placeholder", "second_label"):
                if a.get(k):
                    self.assertIn(a[k], darkroom.EN, k)
        for table in (darkroom.EDIT_MODELS, darkroom.GEN_MODELS):
            for m in table.values():
                self.assertIn(m["hint"], darkroom.EN)
        prompts = client.get("/darkroom/api/prompts", headers=en).get_json()
        self.assertEqual(prompts["topics"][0], "Weather & light")
        self.assertEqual(prompts["prompts"][0]["title"], "Sunny day")
        self.assertEqual(prompts["prompts"][0]["topic"], "Weather & light")
        self.assertNotIn("en", prompts["prompts"][0])
        self.assertEqual(client.get("/darkroom/api/prompts").get_json()["prompts"][0]["title"], "Sonniger Tag")
        r = client.post("/darkroom/api/jobs", data={"action": "generate"}, headers=en)
        self.assertEqual(r.get_json()["error"], "What should be in the picture? – please describe it")

    def test_what_a_job_keeps_is_translated_on_the_way_out(self):
        job = {"id": "x", "state": "failed", "label": "Ändern", "model_label": "Form behalten",
               "phase": "Stelle 2 von 3 …", "error": "Startbild: ComfyUI läuft nicht (mehr)", "action": "edit"}
        with darkroom.app.test_request_context(headers={"X-Darkroom-Lang": "en"}):
            out = darkroom.public(job)
        self.assertEqual((out["label"], out["model_label"], out["phase"], out["error"]),
                         ("Edit", "Keep shape", "Spot 2 of 3 …", "First frame: ComfyUI is not running (any more)"))
        with darkroom.app.test_request_context():
            self.assertEqual(darkroom.public(job)["label"], "Ändern")
        self.assertEqual(darkroom.message(dict(job, model_label=None), "en")["title"], "Failed: Edit")
        done = dict(job, state="done", started=100, finished=120, model_label="Qwen-Image Turbo", text="")
        self.assertEqual(darkroom.message(done, "en")["title"], "Done: Edit · Qwen-Image Turbo · 20 s")
        self.assertEqual(darkroom.message(done, "en")["body"], "Tap to see it")
        self.assertEqual(darkroom.message(done)["title"], "Fertig: Ändern · Qwen-Image Turbo · 20 s")
        form = darkroom.edit_form({"action": "remove", "model": "m", "text": "the bin", "lang": "en"})
        self.assertEqual(form["prompt"], "Remove the bin completely from the photo, so that nothing of it is left, "
                                         "and fill the spot with what is behind it. Everything else stays exactly as it is.")
        self.assertTrue(darkroom.edit_form({"action": "remove", "model": "m", "text": "x"})["prompt"].startswith("Entferne x"))

    def test_the_help_is_the_gallery_section_in_the_page_language(self):
        docs = Path(self.tmp.name) / "docs"
        (docs / "help").mkdir(parents=True); (docs / "media").mkdir()
        (docs / "help" / "darkroom.en.html").write_text("<h1>Darkroom</h1>")
        (docs / "help" / "darkroom.de.html").write_text("<h1>Darkroom: Fotos</h1>")
        (docs / "help" / "media.txt").write_text("a.jpg\n")
        (docs / "media" / "a.jpg").write_bytes(b"jpg")
        (docs / "media" / "b.jpg").write_bytes(b"other")
        darkroom.ARGS.docs = str(docs)
        client = darkroom.app.test_client()
        self.assertIn("Fotos", client.get("/darkroom/help?lang=de").get_data(as_text=True))
        self.assertNotIn("Fotos", client.get("/darkroom/help?lang=en").get_data(as_text=True))
        self.assertIn("Fotos", client.get("/darkroom/help", headers={"Accept-Language": "de-DE,de"}).get_data(as_text=True))
        self.assertEqual(client.get("/darkroom/help/media/a.jpg").data, b"jpg")
        for name in ("b.jpg", "..%2Fhelp%2Fmedia.txt"):          # only what the help lists
            self.assertEqual(client.get(f"/darkroom/help/media/{name}").status_code, 404)
        darkroom.ARGS.docs = str(docs / "none")
        self.assertEqual(client.get("/darkroom/help").status_code, 404)

    def test_the_status_says_the_version(self):
        from unittest import mock
        darkroom.ARGS.version, darkroom.ARGS.comfy_slot = "9.9.9", 9
        with mock.patch.object(darkroom, "api_status", return_value=(True, True)):
            self.assertEqual(darkroom.app.test_client().get("/darkroom/api/status").get_json()["version"], "9.9.9")
        self.assertIn('id="version"', darkroom.app.test_client().get("/darkroom").get_data(as_text=True))

    def test_the_old_address_leads_to_the_new_one(self):
        client = darkroom.app.test_client()
        for path in ("/fotos", "/fotos/"):
            r = client.get(path)
            self.assertEqual((r.status_code, r.headers["Location"]), (301, "/darkroom"))
        self.assertIn("<title>Darkroom</title>", client.get("/darkroom").get_data(as_text=True))

    def test_actions_carry_the_short_text_hint(self):
        from unittest import mock
        with mock.patch.object(darkroom.requests, "get", side_effect=darkroom.requests.ConnectionError):
            got = {a["id"]: a for a in darkroom.app.test_client().get("/darkroom/api/actions").get_json()["actions"]}
        self.assertEqual(got["paint"]["short_hint"][0], 2)
        self.assertIn("Materialien", got["restyle"]["short_hint"][1])
        self.assertIsNone(got["edit"]["short_hint"])

    def test_art_makes_the_prompt_from_the_style(self):
        _, form, _ = self.sent(action="art", style="pencil", text="Wie in einem Skizzenbuch.")
        self.assertEqual(form["model"], "qwen-image-21-turbo")
        self.assertEqual(form["prompt"], "Turn this photo into a detailed pencil drawing, graphite on white paper,"
                                         " fine hatching. Keep the composition and everything in it; add nothing."
                                         " Wie in einem Skizzenbuch.")
        form = self.sent(action="art", style="nonsense")[1]
        self.assertTrue(form["prompt"].startswith("Turn this photo into a delicate watercolour"))
        self.assertTrue(form["prompt"].endswith("with its colours; add nothing."))

    def test_the_cropper_straightens_by_degrees_without_empty_corners(self):
        page = (ROOT / "darkroom.html").read_text()
        for word in ('id="kAngle" min="-15" max="15" step="0.1"', "function levelScale(", "function commitAngle(",
                     '$("kAngle").onchange = commitAngle', ".crop.leveling::after"):
            self.assertIn(word, page)
        # the largest box of the picture's shape inside it turned: 3:4 at 2.5° keeps 94.6 %
        import math
        w, h, r = 3, 4, math.radians(2.5)
        k = min(w / (w * math.cos(r) + h * math.sin(r)), h / (w * math.sin(r) + h * math.cos(r)))
        self.assertAlmostEqual(k, 0.9459, places=3)

    def test_fixed_prompts_name_no_people_that_may_not_be_there(self):
        # named, people were drawn into an ice cave that had none (Scharf machen, Als Kunstwerk)
        for key in ("restore", "sharpen", "glass"):
            with self.subTest(key):
                self.assertNotRegex(darkroom.ACTIONS[key]["prompt"], r"(?i)\b(people|person|faces?)\b")
        for _, _, keep in darkroom.STYLES.values():
            self.assertNotIn("people", keep)

    def test_paint_can_keep_the_shape(self):
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(buf, "PNG")
        _, form, files = self.sent(action="paint", text="red leather", keep="1", mask=buf.getvalue())
        self.assertEqual(form["model"], "qwen-image-21-canny-inpaint-turbo")
        self.assertIn("mask", files)

    def test_cutout_asks_for_layers_and_keeps_transparency(self):
        _, form, _ = self.sent(action="cutout", text="the guitar")
        self.assertEqual((form["model"], form["layers"], form["prompt"]), ("qwen-image-layered-control", "2", "the guitar"))

    @unittest.skipIf(shutil.which("ffmpeg") is None, "needs ffmpeg")
    def test_talk_sends_the_voice_cut_to_its_longest(self):
        import wave
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b"\0\0" * 16000 * 12)
        path, form, files, job = self.clip(action="talk", audio=buf.getvalue())
        self.assertEqual((path, form["model"]), ("http://api/v1/video/clips", "ltx-25-talking"))
        self.assertEqual(files, ["image[]", "audio"])
        self.assertEqual(job["seconds"], 10)
        self.assertTrue(form["prompt"].startswith("The person speaks"))
        self.assertEqual(self.post(action="talk", image=self.jpeg(64, 64)).status_code, 400)

    @unittest.skipIf(shutil.which("ffmpeg") is None, "needs ffmpeg")
    def test_a_song_is_sung_in_ten_second_sections_and_joined_to_the_frame(self):
        import subprocess, wave
        from unittest import mock
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:                       # 20.04 s: the MP3's padding is no section
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
            w.writeframes(b"\0\0" * int(48000 * 20.04))
        j = darkroom.new_job({"action": "sing", "label": "Singen lassen", "text": "", "quality": "fast",
                              "model": "ltx-25-talking", "video": True, "seconds": 21},
                             [("input.jpg", self.jpeg(64, 64)), ("voice.wav", buf.getvalue()), ("song.audio", buf.getvalue())])
        while not darkroom._queue.empty():
            darkroom._queue.get_nowait()
        clip = Path(self.tmp.name) / "clip.mp4"                 # what the image API sends: 10 s, 24 fps
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=24:duration=10",
                        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", "10", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip)], check=True)
        reply = mock.Mock(status_code=200, content=clip.read_bytes(), headers={"X-Size": "64x64"})
        darkroom.update_job(j["id"], state="running", started=time.time())
        with mock.patch.object(darkroom.requests, "post", return_value=reply) as post:
            darkroom.run_clip(darkroom.read_job(j["id"]), darkroom.job_path(j["id"]))
        self.assertEqual(post.call_count, 2)
        forms = [c.kwargs["data"] for c in post.call_args_list]
        self.assertEqual([f["seconds"] for f in forms], ["10", "10"])
        self.assertEqual(forms[0]["seed"], forms[1]["seed"])            # the same singer in each section
        self.assertEqual((forms[0].get("end_strength"), forms[1].get("end_strength")),
                         ("0.7", None))                                # back on the photo where they join
        self.assertTrue(forms[0]["prompt"].startswith("The person sings"))
        for c in post.call_args_list:
            names = [f[0] for f in c.kwargs["files"]]
            self.assertEqual(names.count("audio"), 1)
            with wave.open(io.BytesIO(c.kwargs["files"][-1][1][1])) as w:
                self.assertEqual(w.getnframes(), 480000)
        out = darkroom.job_path(j["id"]) / "result.mp4"
        frames = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v",
                                 "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(out)],
                                capture_output=True, text=True).stdout.strip()
        self.assertEqual(frames, "480")
        job = darkroom.read_job(j["id"])
        self.assertEqual((job["state"], job["sections"], job["phase"]), ("done", 2, None))
        self.assertFalse(list(darkroom.job_path(j["id"]).glob("part*.mp4")))

    def test_a_song_is_made_from_the_lyrics_a_style_and_a_voice(self):
        from unittest import mock
        client = darkroom.app.test_client()
        self.assertEqual(client.post("/darkroom/api/song", json={"lyrics": " "}).status_code, 400)
        reply = mock.Mock(status_code=200, content=b"ID3mp3")
        with mock.patch.object(darkroom.requests, "post", return_value=reply) as post:
            r = client.post("/darkroom/api/song", json={"lyrics": "Heute ist ein schöner Tag", "style": "rock",
                                                        "voice": "mann", "seconds": 99})
        self.assertEqual((r.status_code, r.mimetype, r.data), (200, "audio/mpeg", b"ID3mp3"))
        body = post.call_args.kwargs["json"]
        self.assertEqual(post.call_args.args[0], "http://api/v1/audio/music")
        self.assertEqual((body["model"], body["duration"], body["language"], body["plan"]),
                         ("ace-step-15-xl-turbo", 60, "de", True))           # long: planned
        self.assertEqual(body["prompt"], "energetic rock, electric guitars, drums, male vocals")
        self.assertEqual(body["lyrics"], "[Verse]\nHeute ist ein schöner Tag")
        with mock.patch.object(darkroom.requests, "post", return_value=reply) as post:
            client.post("/darkroom/api/song", json={"lyrics": "[Chorus]\nla la"})
        self.assertEqual(post.call_args.kwargs["json"]["lyrics"], "[Chorus]\nla la")   # marked: as it is
        self.assertIs(post.call_args.kwargs["json"]["plan"], False)    # 20 s: the plan left the singing out

    def test_music_is_a_job_of_its_own(self):
        from unittest import mock
        r = self.post(action="music", model="song", style="rock", voice="mann", language="en", seconds="120",
                      lyrics="Hello\r\nworld", bpm="999", key="A minor", n="2")
        self.assertEqual(r.status_code, 200, r.get_json())
        jobs = r.get_json()
        self.assertEqual([(j["variant"], j["variants"]) for j in jobs], [(1, 2), (2, 2)])
        jid = jobs[0]["id"]
        reply = mock.Mock(status_code=200, content=b"fLaC", headers={"X-Seed": "7"})

        def convert(cmd, **kw):
            Path(cmd[-1]).write_bytes(b"made " + cmd[-1][-3:].encode())
            return mock.Mock(returncode=0)
        with mock.patch.object(darkroom.requests, "post", return_value=reply) as post, \
                mock.patch.object(darkroom.subprocess, "run", side_effect=convert):
            darkroom.run_job(jid)
        self.assertEqual(post.call_args.args[0], "http://api/v1/audio/music")
        self.assertEqual(post.call_args.kwargs["json"],
                         {"model": "ace-step-15-xl-turbo", "prompt": "energetic rock, electric guitars, drums, male vocals",
                          "duration": 120, "response_format": "flac", "lyrics": "[Verse]\nHello\nworld", "language": "en", "plan": True,
                          "bpm": 220, "key": "A minor"})
        self.assertEqual((darkroom.read_job(jid)["state"], darkroom.read_job(jid)["seed"]), ("done", "7"))
        client = darkroom.app.test_client()
        r = client.get(f"/darkroom/api/jobs/{jid}/result?download=1")
        self.assertEqual((r.status_code, r.mimetype, r.data), (200, "audio/mpeg", b"made mp3"))
        self.assertEqual(darkroom.read_job(jid)["formats"], ["mp3", "ogg", "flac"])
        with mock.patch.object(darkroom.subprocess, "run", side_effect=convert) as run:
            for _ in range(2):                                             # made when asked for, once
                g = client.get(f"/darkroom/api/jobs/{jid}/result?format=ogg&download=1")
                self.assertEqual((g.mimetype, g.data), ("audio/ogg", b"made ogg"))
            self.assertEqual(run.call_count, 1)
            self.assertIn("-map_metadata", run.call_args.args[0])          # a game's file without the prompts in it
        self.assertEqual(client.get(f"/darkroom/api/jobs/{jid}/result?format=flac").data, b"fLaC")
        self.assertEqual(client.get(f"/darkroom/api/jobs/{jid}/result?format=wav").status_code, 404)
        self.assertIn(".mp3", r.headers["Content-Disposition"])
        for which in ("result?thumb=1", "input", "poster"):
            self.assertEqual(client.get(f"/darkroom/api/jobs/{jid}/{which}").status_code, 404, which)
        ids = lambda kind: {j["id"] for j in client.get(f"/darkroom/api/archive?kind={kind}&q=world").get_json()["items"]}
        self.assertIn(jid, ids("music"))                                   # found by its lyrics
        self.assertNotIn(jid, ids("image") | ids("video"))
        self.assertEqual(self.post(action="check", **{"from": jid}).status_code, 400)     # no picture

    def test_an_instrumental_has_no_lyrics_and_is_not_written_out(self):
        from unittest import mock
        jid = self.post(action="music", model="instrumental", category="sfx", seconds="10", text="Regen",
                        style="film").get_json()[0]["id"]
        reply = mock.Mock(status_code=200, content=b"fLaC", headers={})
        with mock.patch.object(darkroom.requests, "post", return_value=reply) as post, \
                mock.patch.object(darkroom, "music_file"), \
                mock.patch.object(darkroom, "in_english", return_value="rain"):
            darkroom.run_job(jid)
        self.assertEqual(post.call_args.kwargs["json"],                    # a sound has no style
                         {"model": "stable-audio-3-medium", "prompt": "rain", "duration": 10, "response_format": "flac",
                          "reprompt": False})

    def test_a_loop_is_made_longer_and_cut_or_left_as_it_is(self):
        from unittest import mock
        reply = mock.Mock(status_code=200, content=b"fLaC", headers={})
        found = {"start": 1.0, "seconds": 29.5, "match": 0.2}
        for effect, want in ((found, found), (RuntimeError("too short"), {"failed": True})):
            jid = self.post(action="music", model="instrumental", style="film", seconds="30", loop="1").get_json()[0]["id"]

            def make(src, dst, seconds, fade, effect=effect):
                if isinstance(effect, Exception):
                    raise effect
                Path(dst).write_bytes(b"loop")
                return effect
            with mock.patch.object(darkroom.requests, "post", return_value=reply) as post, \
                    mock.patch.object(darkroom, "music_file"), \
                    mock.patch.dict(sys.modules, musicloop=mock.Mock(make=make)):
                darkroom.run_job(jid)
            job = darkroom.read_job(jid)
            self.assertEqual((job["state"], job["loop"]), ("done", want))
            self.assertEqual(post.call_args.kwargs["json"]["duration"], 60)
            self.assertIn("no ending", post.call_args.kwargs["json"]["prompt"])
            d = darkroom.job_path(jid)
            self.assertEqual((d / "result.flac").read_bytes(), b"fLaC" if want.get("failed") else b"loop")
            self.assertFalse((d / "whole.flac").exists())
        songs = self.post(action="music", model="song", style="pop", lyrics="la", loop="1").get_json()
        self.assertNotIn("loop", songs[0]["music"])                        # a song has a beginning and an end

    def test_a_loop_is_cut_on_the_beat_and_joins(self):
        try:
            import numpy as np
            import musicloop
        except ImportError:
            self.skipTest("no numpy")
        rate, beat = musicloop.RATE, musicloop.RATE // 2                    # 120 bpm: phrases of 8 s
        t = np.arange(beat) / rate
        notes = [220, 277, 330, 440, 294, 370, 440, 587, 247, 311, 370, 494, 330, 415, 494, 659]
        x = np.tile(np.concatenate([np.sin(2 * np.pi * f * t) * np.exp(-6 * t) for f in notes]), 5)[:36 * rate] * 0.5
        x[-4 * rate:] *= np.linspace(1, 0, 4 * rate) ** 2                  # it fades out
        x = np.stack([x, x], 1).astype(np.float32)
        a, length, match = musicloop.find(x, 24, rate // 4)
        self.assertAlmostEqual(length / rate, 24, delta=0.01)
        self.assertLess(a + length, 33 * rate)                             # not into the ending
        self.assertLess(match, 0.2)
        y = musicloop.cut(x, a, length, rate // 4)
        self.assertEqual(len(y), length)
        self.assertLess(abs(float(y[0, 0] - y[-1, 0])), 0.1)               # no click at the join
        with self.assertRaises(RuntimeError):
            musicloop.find(x[:10 * rate], 60, rate // 4)
        # one that grows louder and denser: a shorter loop from its even part, not back to the quiet beginning
        y = np.tile(x[:8 * rate], (8, 1))                                  # 64 s, quiet for 32
        rng = np.random.default_rng(1)
        y[32 * rate:] += np.tile(rng.normal(0, 0.1, (8 * rate, 1)), (4, 1)).astype(np.float32)
        y[:32 * rate] *= 0.2
        a, length, match = musicloop.find(y, 60, rate // 4)
        self.assertGreaterEqual(length / rate, 20)
        self.assertLess(length / rate, 33)
        self.assertLess(match, 0.2)
        self.assertTrue(a + length <= 32.5 * rate or a >= 31 * rate, (a / rate, length / rate))

    @unittest.skipIf(shutil.which("ffmpeg") is None, "needs ffmpeg")
    def test_a_clip_gets_music_at_once_and_keeps_its_picture(self):
        import subprocess

        def made(name, fields, *args):
            d = darkroom.job_path(name)
            d.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-v", "error", "-y", *args], cwd=d, check=True)
            darkroom.write_job(dict({"id": name, "state": "done", "created": 1, "label": "x", "action": "x"}, **fields))
            return d

        def frames(d):
            return subprocess.run(["ffmpeg", "-v", "error", "-i", str(d / "result.mp4"), "-map", "0:v", "-c", "copy", "-f", "md5", "-"],
                                  capture_output=True, text=True).stdout
        clip = made("20260101-000000-aaaaaa", {"video": True, "seconds": 3, "result_size": [64, 48]},
                    "-f", "lavfi", "-i", "testsrc=size=64x48:rate=24:duration=3", "-f", "lavfi", "-i",
                    "sine=frequency=300:duration=3,volume=-20dB", "-shortest", "result.mp4")
        made("20260101-000000-bbbbbb", {"music": {"kind": "instrumental"}, "text": "Trommeln", "loop": {"seconds": 1, "match": 0.1}},
             "-f", "lavfi", "-i", "sine=frequency=900:duration=1", "result.flac")

        def ask(video="20260101-000000-aaaaaa", music="20260101-000000-bbbbbb", mix="only"):
            return self.post(action="score", video=video, music=music, mix=mix)

        def level(jid, hz, at):                                            # how loud this tone is there
            r = subprocess.run(["ffmpeg", "-hide_banner", "-ss", str(at), "-t", "0.5", "-i", str(darkroom.job_path(jid) / "result.mp4"),
                                "-af", f"bandpass=f={hz}:w=60,volumedetect", "-f", "null", "-"], capture_output=True, text=True)
            return float(re.search(r"mean_volume: (-?[\d.]+)", r.stderr)[1])
        jobs = {}
        for mix in ("only", "under", "equal"):
            r = ask(mix=mix)
            self.assertEqual(r.status_code, 200, r.get_json())
            job = r.get_json()[0]
            jobs[mix] = job["id"]
            self.assertEqual((job["state"], job["text"], job["parent"], job["result_size"]),
                             ("done", "Trommeln", "20260101-000000-aaaaaa", [64, 48]))
            self.assertEqual(frames(darkroom.job_path(job["id"])), frames(clip))       # the picture untouched
        self.assertGreater(level(jobs["only"], 900, 1.2), -25)             # past the piece's 1 s: the loop goes round
        self.assertLess(level(jobs["only"], 300, 1.2), level(jobs["equal"], 300, 1.2) - 15)     # the clip's own sound is gone
        self.assertAlmostEqual(level(jobs["equal"], 900, 1.2) - level(jobs["under"], 900, 1.2), 12, delta=2)
        self.assertLess(level(jobs["only"], 900, 2.5), level(jobs["only"], 900, 1.2) - 3)       # faded out
        again = ask(video=jobs["only"], mix="under").get_json()[0]         # other music: from the clip as it was
        self.assertEqual(again["parent"], "20260101-000000-aaaaaa")
        for bad in ({"video": "20260101-000000-bbbbbb"}, {"music": "20260101-000000-aaaaaa"}, {"mix": "x"}, {"video": "../x"}):
            self.assertEqual(ask(**bad).status_code, 400, bad)

    @unittest.skipIf(shutil.which("ffmpeg") is None, "needs ffmpeg")
    def test_clips_go_on_are_joined_and_come_from_outside(self):
        import subprocess
        from unittest import mock
        from PIL import Image

        def film(name, size, seconds, hz, *more, rate=24):
            path = Path(self.tmp.name) / name
            sound = ["-f", "lavfi", "-i", f"sine=frequency={hz}:duration={seconds}"] if hz else []
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}:duration={seconds}",
                            *sound, *more, str(path)], check=True)
            return path.read_bytes()

        def up(name, data, **form):
            return self.post(action="own", file=(io.BytesIO(data), name), **form)
        client = darkroom.app.test_client()
        r = up("Mein Urlaub.mov", film("a.mov", "160x120", 2, 300, "-metadata", "location=+48.1+011.5/"))
        self.assertEqual(r.status_code, 200, r.get_json())
        a = r.get_json()[0]
        self.assertEqual((a["label"], a["text"], a["video"], a["seconds"], a["result_size"]), ("Eigenes Video", "Mein Urlaub", True, 2, [160, 120]))
        d = darkroom.job_path(a["id"])
        self.assertEqual(sorted(f.name for f in d.iterdir()), ["job.json", "result.mp4", "result.poster.jpg"])      # the upload itself is gone
        self.assertNotIn(b"+48.1", (d / "result.mp4").read_bytes())
        # it goes on from its last picture
        last = Image.open(io.BytesIO(client.get(f"/darkroom/api/jobs/{a['id']}/last").data))
        self.assertEqual(last.size, (160, 120))
        b = self.post(**{"action": "animate", "text": "x", "from": a["id"], "seconds": "3"}).get_json()[0]
        self.assertEqual((b["continues"], b["input_size"]), (a["id"], [160, 120]))
        again = self.post(action="animate", text="x", image=self.jpeg(64, 64), continues=a["id"]).get_json()[0]
        self.assertEqual(again["continues"], a["id"])                      # Nochmal
        while not darkroom._queue.empty():
            darkroom._queue.get_nowait()
        (darkroom.job_path(b["id"]) / "result.mp4").write_bytes(film("b.mp4", "160x120", 1, 900))
        darkroom.update_job(b["id"], state="done", seconds=1)
        c = up("hoch.webm", film("c.webm", "120x160", 1, 0, rate=30), want="video").get_json()[0]      # another shape and rate, no sound
        r = self.post(action="join", videos=",".join((a["id"], b["id"], c["id"])))
        self.assertEqual(r.status_code, 200, r.get_json())
        j = r.get_json()[0]
        path = darkroom.job_path(j["id"]) / "result.mp4"
        seen = darkroom.probe(path)
        self.assertEqual((j["seconds"], j["result_size"], j["joined"]), (4, [160, 120], [a["id"], b["id"], c["id"]]))
        self.assertEqual(int(seen["video"]["nb_frames"]), 48 + 23 + 24)    # the repeated picture left out
        self.assertAlmostEqual(float(seen["audio"]["duration"]), 95 / 24, delta=0.05)

        def level(hz, at):
            r = subprocess.run(["ffmpeg", "-hide_banner", "-ss", str(at), "-t", "0.4", "-i", str(path),
                                "-af", f"bandpass=f={hz}:w=60,volumedetect", "-f", "null", "-"], capture_output=True, text=True)
            return float(re.search(r"mean_volume: (-?[\d.]+)", r.stderr)[1])
        self.assertGreater(level(300, 1.5), level(300, 2.3) + 15)          # each picture keeps its sound
        self.assertGreater(level(900, 2.3), level(900, 1.5) + 15)
        self.assertLess(level(900, 3.3), -60)
        # music: from a sound file, or a video's sound; then under a clip like any piece
        for name, data in (("lied.mp3", film("l.mp3", "16x16", 2, 500, "-map", "1:a")), ("clip.mp4", film("d.mp4", "64x64", 2, 500))):
            m = up(name, data, want="music").get_json()[0]
            self.assertEqual((m["label"], m["music"], m["seconds"], m.get("video")), ("Eigene Musik", {"kind": "own"}, 2, None), name)
            self.assertEqual(client.get(f"/darkroom/api/jobs/{m['id']}/result?format=ogg").status_code, 200)
            self.assertEqual(self.post(action="score", video=j["id"], music=m["id"], mix="under").status_code, 200)
        # HDR: its white (HLG 75 %) comes out bright, its colours in range
        hdr = self.tmp.name + "/hdr.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0xBFBFBF:size=64x64:rate=24:duration=1", "-vf",
                        "format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc", "-c:v", "ffv1", hdr], check=True)
        h = up("hdr.mkv", Path(hdr).read_bytes()).get_json()[0]
        white = Image.open(io.BytesIO(client.get(f"/darkroom/api/jobs/{h['id']}/last").data)).convert("L").getpixel((32, 32))
        self.assertGreater(white, 200); self.assertLess(white, 250)
        # what it does not take
        before = len(darkroom.all_jobs())
        playlist = f"#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\n{path}\n#EXT-X-ENDLIST\n".encode()
        listed = f"ffconcat version 1.0\nfile '{path}'\n".encode()
        for name, data, form in (("x.mp4", b"no film", {}), ("x.jpg", self.jpeg(64, 64), {}), ("x.m3u8", playlist, {}),
                                 ("x.mp4", playlist, {}), ("x.mp4", listed, {}), ("l.mp3", film("l2.mp3", "16x16", 1, 500, "-map", "1:a"), {"want": "video"})):
            self.assertEqual(up(name, data, **form).status_code, 400, name)
        with mock.patch.object(darkroom, "OWN_VIDEO_MAX", 0.5), mock.patch.object(darkroom, "probe", return_value={"video": {"x": 1}, "audio": None, "seconds": 9}):
            self.assertEqual(up("x.mp4", b"x").status_code, 400)           # too long
        for bad in ("", a["id"], f"{a['id']},../x", f"{a['id']},{m['id']}"):
            self.assertEqual(self.post(action="join", videos=bad).status_code, 400, bad)
        self.assertEqual(len(darkroom.all_jobs()), before)                 # and nothing left behind
        self.assertEqual(client.get(f"/darkroom/api/jobs/{m['id']}/last").status_code, 404)

    def test_a_picture_is_made_after_a_reference(self):
        from unittest import mock
        from PIL import Image
        sent = {}

        class Answer:
            status_code = 200

            @staticmethod
            def json():
                buf = io.BytesIO(); Image.new("RGB", (32, 16)).save(buf, "PNG")
                return {"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}], "seed": 5}

        def post(url, **kw):
            sent.update(kw, url=url)
            return Answer
        jobs = self.post(action="generate", ref="person", image=self.jpeg(1600, 1200), text="am Strand", aspect="16:9", n="2").get_json()
        self.assertEqual(len(jobs), 2)
        self.assertEqual((jobs[0]["ref"], jobs[0]["model"], jobs[0]["usual"] > 0), ("person", next(iter(darkroom.REF_MODELS)), True))
        self.assertLess(jobs[0]["input_size"][0], 1200)
        with mock.patch.object(darkroom.requests, "post", post):
            darkroom.run_job(jobs[0]["id"])
        self.assertTrue(sent["url"].endswith("/v1/images/edits"))
        self.assertEqual((sent["data"]["size"], len(sent["files"])), (darkroom.ASPECTS["16:9"], 1))
        self.assertTrue(sent["data"]["prompt"].startswith("Create a new photo of the person") and sent["data"]["prompt"].endswith("am Strand"))
        self.assertEqual(darkroom.read_job(jobs[0]["id"])["state"], "done")
        after = self.post(action="generate", ref="style", **{"from": jobs[0]["id"]}, text="ein Fuchs").get_json()[0]
        self.assertEqual((after["parent"], after["ref"]), (jobs[0]["id"], "style"))
        for bad in ({"ref": "person"}, {"ref": "x", "image": self.jpeg(20, 20)}, {"ref": "style", "image": self.jpeg(20, 20), "model": "z-image-turbo"}):
            self.assertEqual(self.post(action="generate", text="x", **bad).status_code, 400, bad)
        plain = self.post(action="generate", text="ein Fuchs").get_json()[0]
        self.assertNotIn("ref", plain)

    def test_the_sliders_set_light_and_colour_without_a_model(self):
        from unittest import mock
        from PIL import Image
        im = Image.new("RGBA", (4, 1))
        for x, c in enumerate(((0, 0, 0, 255), (128, 128, 128, 255), (200, 80, 40, 255), (255, 255, 255, 0))):
            im.putpixel((x, 0), c)
        buf = io.BytesIO(); im.save(buf, "PNG")

        def ask(**kw):
            with mock.patch.object(darkroom.requests, "post", side_effect=AssertionError("no model")):
                return self.post(action="adjust", **{k: str(v) for k, v in kw.items() if k != "image"}, **{k: v for k, v in kw.items() if k == "image"})

        def pixels(job):
            r = Image.open(darkroom.job_path(job["id"]) / "result.png")
            return [r.getpixel((x, 0)) for x in range(4)]
        first = ask(image=buf.getvalue(), light=50).get_json()[0]
        self.assertEqual((first["state"], first["png"], first["adjust"]["light"], first["result_size"]), ("done", True, 50, [4, 1]))
        black, grey, red, clear = pixels(first)
        self.assertEqual((black[:3], clear), ((0, 0, 0), (255, 255, 255, 0)))      # the ends stay, and what is see-through
        self.assertEqual(grey[0], grey[2]); self.assertGreater(grey[0], 150)
        again = ask(again=first["id"], colour=-100, contrast=40).get_json()[0]     # from the first picture, not the first result
        self.assertEqual((again["parent"], again["adjust"]["light"]), (None, 0))
        _, grey, red, _ = pixels(again)
        self.assertEqual(len(set(red[:3])), 1)
        self.assertAlmostEqual(grey[0], 128, delta=1)
        warm = pixels(ask(**{"image": buf.getvalue(), "warmth": 100}).get_json()[0])[1]
        self.assertGreater(warm[0], warm[2] + 40)
        photo = ask(image=self.jpeg(40, 20, orientation=6), light=-900).get_json()[0]
        self.assertEqual((photo["result_size"], photo["png"], photo["adjust"]["light"]), ([20, 40], False, -100))
        for bad in ({"image": buf.getvalue()}, {"light": 5}, {"image": b"x", "light": 5}, {"image": buf.getvalue(), "light": "x"},
                    {"again": photo["id"][:-1] + "z", "light": 5}):
            self.assertEqual(ask(**bad).status_code, 400, bad)

    @unittest.skipIf(shutil.which("node") is None, "needs node")
    def test_the_pages_script_can_be_read(self):
        import subprocess
        script = max(re.findall(r"<script>(.*?)</script>", (ROOT / "darkroom.html").read_text(), re.S), key=len)
        path = Path(self.tmp.name) / "page.js"
        path.write_text(script)
        r = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[:400])

    def test_the_manual_has_a_chapter_for_every_action(self):
        page = (ROOT / "darkroom.html").read_text()
        for lang in ("de", "en"):
            manual = (ROOT / "docs" / "help" / f"darkroom.{lang}.html").read_text()
            chapters = set(re.findall(r'id="([^"]+)"', manual))
            self.assertEqual(set(darkroom.ACTIONS) - chapters, set(), lang)
            self.assertEqual(set(re.findall(r'LANG \+ "#([a-z][\w-]*)"', page)) - chapters, set(), lang)
            self.assertIn("reference", chapters)
        words = re.sub(r"<[^>]+>", "", (ROOT / "docs" / "help" / "darkroom.de.html").read_text())
        buttons = re.findall(r'<button[^>]*id="(?:v|sel|t|arch|trash)[A-Z]\w*"[^>]*>(?:<svg.*?</svg>)?([^<]+)</button>', page)
        self.assertGreater(len(buttons), 15)
        self.assertEqual({b.strip(" ☆★") for b in buttons if b.strip(" ☆★") not in words} - {"Schließen", "Abbrechen"}, set())

    def test_a_running_job_says_how_far_it_is(self):
        from unittest import mock
        job = darkroom.new_job({"action": "sing", "label": "Singen", "model": "m", "text": ""})
        while not darkroom._queue.empty():
            darkroom._queue.get_nowait()
        darkroom.update_job(job["id"], state="running", started=time.time(), part=[2, 4])
        client, asked = darkroom.app.test_client(), []

        def far(answer, status=200):
            def get(url, **kw):
                asked.append(url)
                return mock.Mock(status_code=status, json=lambda: answer)
            for k, (_, p) in list(darkroom._progress.items()):
                darkroom._progress[k] = (0, p)                             # the second is over
            with mock.patch.object(darkroom.requests, "get", side_effect=get):
                client.get("/darkroom/api/jobs")
                return client.get(f"/darkroom/api/jobs/{job['id']}").get_json()["progress"]
        self.assertEqual(far({}, 404), {"phase": "steps", "share": 0.25})
        self.assertEqual(far({"phase": "steps", "share": 0.5, "step": 4, "steps": 8}),
                         {"phase": "steps", "share": 0.375, "step": 4, "steps": 8})        # the second of four parts, half done
        self.assertEqual(asked[-1], f"http://api/v1/progress/{job['id']}")
        self.assertEqual(len(asked), 2)                                    # asked once for several pages
        self.assertEqual(far({}, 404), {"phase": "finishing", "share": 0.5})                # done there, on its way here
        darkroom.update_job(job["id"], part=[3, 4])
        self.assertEqual(far({}, 404), {"phase": "steps", "share": 0.5})   # between two parts
        self.assertEqual(darkroom.named(job), {"X-Request-Id": job["id"]})

    @unittest.skipIf(shutil.which("ffmpeg") is None, "needs ffmpeg")
    def test_a_clip_gets_twice_the_pictures_in_parts(self):
        import subprocess
        from unittest import mock
        d = darkroom.job_path("20260101-000000-cccccc")
        d.mkdir(parents=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=24:duration=4", "-f", "lavfi",
                        "-i", "sine=duration=4", str(d / "result.mp4")], check=True)
        darkroom.write_job({"id": d.name, "state": "done", "created": 1, "label": "x", "action": "x", "video": True, "seconds": 4, "text": "Wellen"})
        got = []

        def post(url, headers=None, data=None, files=None, timeout=None):
            path = Path(self.tmp.name) / "in.mp4"
            path.write_bytes(files["video"][1].read())
            n = int(darkroom.probe(path)["video"]["nb_frames"])
            got.append((url, headers["X-Request-Id"], n))
            out = Path(self.tmp.name) / "out.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=48:duration=9", "-frames:v", str(2 * n - 1), str(out)], check=True)
            return mock.Mock(status_code=200, content=out.read_bytes())
        with mock.patch.object(darkroom, "SMOOTH_PART", 40), mock.patch.object(darkroom.requests, "post", side_effect=post), \
             mock.patch.object(darkroom, "notify"):
            job = self.post(action="smooth", video=d.name).get_json()[0]
            self.assertEqual((job["state"], job["model_label"], job["text"], job["smooth"]), ("queued", "48 Bilder/s", "Wellen", True))
            darkroom.run_job(job["id"])
        job = darkroom.read_job(job["id"])
        self.assertEqual((job["state"], job.get("error")), ("done", None))
        self.assertEqual(got, [("http://api/v1/video/smooth", job["id"], n) for n in (41, 41, 16)])       # 96 pictures, the ends shared
        here = darkroom.job_path(job["id"])
        self.assertEqual(sorted(f.name for f in here.iterdir()), ["job.json", "result.mp4", "result.poster.jpg"])
        seen = darkroom.probe(here / "result.mp4")
        self.assertEqual((seen["video"]["nb_frames"], seen["video"]["avg_frame_rate"]), ("191", "48/1"))
        self.assertAlmostEqual(float(seen["audio"]["duration"]), 4, delta=0.1)
        self.assertTrue((d / "result.mp4").is_file())
        self.assertEqual(self.post(action="smooth", video=job["id"]).status_code, 400)     # smooth already
        with mock.patch.object(darkroom, "SMOOTH_SECONDS", 2):
            self.assertEqual(self.post(action="smooth", video=d.name).status_code, 400)

    @unittest.skipIf(shutil.which("ffmpeg") is None, "needs ffmpeg")
    def test_a_video_twice_as_large_or_without_people(self):
        import subprocess
        from unittest import mock
        d = darkroom.job_path("20260101-000000-dddddd")
        d.mkdir(parents=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=150x100:rate=24:duration=4", "-f", "lavfi",
                        "-i", "sine=duration=4", str(d / "result.mp4")], check=True)
        darkroom.write_job({"id": d.name, "state": "done", "created": 1, "label": "x", "action": "x", "video": True, "seconds": 4, "text": "Wellen"})
        got = []

        def post(url, headers=None, data=None, files=None, timeout=None):
            path = Path(self.tmp.name) / "in.mp4"
            path.write_bytes(files["video"][1].read())
            film = darkroom.probe(path)["video"]
            got.append((url, film["width"], film["height"], int(film["nb_frames"]), film["avg_frame_rate"]))
            return mock.Mock(status_code=200, content=path.read_bytes())
        for action, end, size, part, passes in (("double", "upscale", [300, 200], 50, [41, 41, 41]), ("clean", "clean", [150, 100], 10**6, [97])):
            got.clear()
            with mock.patch.dict(darkroom.VIDEO_EDITS[action], part=part), mock.patch.object(darkroom.requests, "post", side_effect=post), \
                 mock.patch.object(darkroom, "notify"):
                r = self.post(action=action, video=d.name)
                self.assertEqual(r.status_code, 200, r.get_json())
                job = r.get_json()[0]
                self.assertEqual((job["state"], job["text"], job["parent"], job["result_size"]), ("queued", "Wellen", d.name, size))
                darkroom.run_job(job["id"])
            job = darkroom.read_job(job["id"])
            self.assertEqual((job["state"], job.get("error")), ("done", None))
            # sides that divide by 32, 8n + 1 pictures
            self.assertEqual(got, [(f"http://api/v1/video/{end}", 160, 96, n, "24/1") for n in passes])
            here = darkroom.job_path(job["id"])
            self.assertEqual(sorted(f.name for f in here.iterdir()), ["job.json", "result.mp4", "result.poster.jpg"])
            seen = darkroom.probe(here / "result.mp4")
            self.assertEqual((seen["video"]["width"], seen["video"]["height"], seen["video"]["nb_frames"], seen["video"]["avg_frame_rate"]),
                             (*size, "96", "24/1"))
            self.assertAlmostEqual(float(seen["audio"]["duration"]), 4, delta=0.1)
        for limit in ({"seconds": 2}, {"pixels": 1000}):
            with mock.patch.dict(darkroom.VIDEO_EDITS["double"], limit):
                self.assertEqual(self.post(action="double", video=d.name).status_code, 400)
        with mock.patch.dict(darkroom.VIDEO_EDITS["clean"], pixels=3750):                  # too large for the model: made smaller
            self.assertEqual(self.post(action="clean", video=d.name).get_json()[0]["result_size"], [74, 50])
        with mock.patch.dict(darkroom.VIDEO_EDITS["clean"], all=96 * 3750):               # too much for one pass
            self.assertEqual(self.post(action="clean", video=d.name).get_json()[0]["result_size"], [74, 50])

    def test_the_passes_of_a_long_video_overlap(self):
        for count in (5, 121, 122, 200, 480, 961):
            cuts = darkroom.edit_cuts(count, 121)
            self.assertEqual((cuts[0][0], cuts[-1][1]), (0, count))
            self.assertLessEqual(max(b - a for a, b in cuts), 121)
            self.assertTrue(all(a[1] - b[0] == darkroom.EDIT_FADE for a, b in zip(cuts, cuts[1:])), cuts)

    def test_music_refuses_what_it_cannot_make(self):
        for form in ({"model": "song", "style": "pop"}, {"model": "song", "lyrics": "la"}, {"model": "nope"},
                     {"model": "instrumental"}, {"model": "instrumental", "category": "sfx", "style": "film"},
                     {"model": "instrumental", "style": "film", "seconds": "61"},
                     {"model": "song", "style": "pop", "lyrics": "x" * 4001}):
            self.assertEqual(self.post(action="music", **form).status_code, 400, form)

    def test_lyrics_are_cut_to_what_the_song_has_room_for(self):
        self.assertEqual(darkroom.clip_lines("[Verse]\na\nb\n\n[Chorus]\nc\nd", 2), "[Verse]\na\nb")
        self.assertEqual(darkroom.clip_lines("[Verse]\na\nb", 5), "[Verse]\na\nb")
        self.assertEqual(darkroom.clip_lines("[Verse]\na\nb\n\n[Chorus]\nc\nd", 3), "[Verse]\na\nb")   # not a chorus of one line
        self.assertEqual(darkroom.clip_lines("a\n[Chorus]\nc", 5), "a\n[Chorus]\nc")                 # nothing cut

    def clip(self, **form):
        """A video job run against a mocked image API: (path, form, files, job)."""
        from unittest import mock
        form.setdefault("image", self.jpeg(64, 64))
        if form.get("action") == "generate":
            del form["image"]
        r = self.post(**form)
        self.assertEqual(r.status_code, 200, r.get_json())
        jid = r.get_json()[0]["id"]
        reply = mock.Mock(status_code=200, content=b"mp4", headers={"X-Size": "640x352", "X-Seed": "5"})
        with mock.patch.object(darkroom.requests, "post", return_value=reply) as post, \
                mock.patch.object(darkroom, "poster"):
            darkroom.run_job(jid)
        job = darkroom.read_job(jid)
        self.assertEqual(job["state"], "done", job.get("error"))
        kw = post.call_args.kwargs
        return post.call_args.args[0], kw["data"], [n for n, _ in kw.get("files") or []], job

    def test_animate_sends_the_picture_for_a_clip(self):
        path, form, files, job = self.clip(action="animate", seconds="3")
        self.assertEqual(path, "http://api/v1/video/clips")
        self.assertEqual((form["model"], form["seconds"], form["quality"]), ("ltx-25-video", "3", "fast"))
        self.assertTrue(form["prompt"].startswith("The scene comes to life"))
        self.assertEqual(files, ["image[]"])
        self.assertEqual((job["result_size"], job["video"]), ([640, 352], True))
        self.assertEqual((darkroom.job_path(job["id"]) / "result.mp4").read_bytes(), b"mp4")

    def test_animate_with_an_end_picture_runs_first_to_last(self):
        _, form, files, job = self.clip(action="animate", image2=self.jpeg(64, 64), quality="best", text="she waves")
        self.assertEqual((form["model"], form["quality"], form["prompt"]), ("ltx-25-first-last-frame", "full", "she waves." + darkroom.SOUND))
        self.assertEqual(files, ["image[]", "image[]"])
        self.assertTrue(job["two"])

    def test_a_clip_has_one_of_the_lengths(self):
        r = self.post(action="animate", image=self.jpeg(64, 64), seconds="30")
        self.assertEqual(r.status_code, 400)

    def test_a_video_from_a_prompt_starts_from_a_picture(self):
        from unittest import mock
        from PIL import Image
        r = self.post(action="generate", model="ltx-25-video", text="a tram in the rain", aspect="9:16",
                      seconds="5", uncensored="1")
        job = r.get_json()[0]
        self.assertEqual((job["label"], job["frame_model"], job["uncensored"]), ("Video", "z-image-turbo-nsfw", True))
        buf = io.BytesIO()
        Image.new("RGB", (704, 1280)).save(buf, "PNG")
        frame = mock.Mock(status_code=200)
        frame.json.return_value = {"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}]}
        clip = mock.Mock(status_code=200, content=b"mp4", headers={"X-Size": "352x640"})
        with mock.patch.object(darkroom.requests, "post", side_effect=[frame, clip]) as post, \
                mock.patch.object(darkroom, "poster"):
            darkroom.run_job(job["id"])
        self.assertEqual(darkroom.read_job(job["id"])["state"], "done")
        (first, kw1), (second, kw2) = [(c.args[0], c.kwargs) for c in post.call_args_list]
        self.assertEqual((first, kw1["json"]["size"], kw1["json"]["model"]),
                         ("http://api/v1/images/generations", "704x1280", "z-image-turbo-nsfw"))
        self.assertEqual((second, kw2["data"]["prompt"]), ("http://api/v1/video/clips", "a tram in the rain"))
        self.assertEqual([n for n, _ in kw2["files"]], ["image[]"])

    def test_the_clip_is_served_and_its_still_as_thumbnail(self):
        from PIL import Image
        _, _, _, job = self.clip(action="animate")
        d = darkroom.job_path(job["id"])
        Image.new("RGB", (64, 36)).save(d / "result.poster.jpg", "JPEG")
        client = darkroom.app.test_client()
        r = client.get(f"/darkroom/api/jobs/{job['id']}/result")
        self.assertEqual((r.status_code, r.mimetype, r.data), (200, "video/mp4", b"mp4"))
        r = client.get(f"/darkroom/api/jobs/{job['id']}/result", headers={"Range": "bytes=1-2"})
        self.assertEqual((r.status_code, r.data), (206, b"p4"))
        self.assertEqual(client.get(f"/darkroom/api/jobs/{job['id']}/result?thumb=1").mimetype, "image/jpeg")
        self.assertEqual(client.get(f"/darkroom/api/jobs/{job['id']}/poster").mimetype, "image/jpeg")


class Gallery(unittest.TestCase):
    """docs/build.py: the German pages, and Darkroom's help made from the same section."""

    def setUp(self):
        sys.path.insert(0, str(ROOT / "docs"))
        import build
        self.build = build

    def test_markdown_has_italics_but_not_in_code(self):
        self.assertEqual(self.build.inline("*Keep shape* 2*3*4 `*k*` **b**"),
                         "<p><i>Keep shape</i> 2*3*4 <code>*k*</code> <b>b</b></p>")

    def test_a_section_in_german_and_as_darkroom_help(self):
        import tempfile
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("pillow")
        pic = sorted((ROOT / "examples").glob("*.png"))[0]
        data = {"title": "g", "sections": [
            {"id": "darkroom", "help": True, "title": "Darkroom", "intro": "en intro",
             "de": {"title": "Darkroom DE", "intro": "de intro"},
             "examples": [{"id": "paint", "title": "Paint over", "public": True, "text": "*Keep shape*",
                           "de": {"title": "Übermalen", "text": "*Form behalten*"},
                           "media": [{"file": f"repo:examples/{pic.name}", "caption": "After",
                                      "caption_de": "Nachher", "public": True}]}]},
            {"id": "other", "title": "Other", "examples": [{"id": "x", "title": "X", "public": True}]}]}
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self.build.Builder(out, True, 100).build(data)
            de = (out / "darkroom.de.html").read_text()
            self.assertIn("<h2>Übermalen</h2>", de)
            self.assertIn("Nachher", de)
            self.assertIn('lang="de"', de)
            self.assertIn('href="darkroom.de.html"', (out / "darkroom.html").read_text())
            self.assertFalse((out / "other.de.html").exists())
            help_de = (out / "help" / "darkroom.de.html").read_text()
            listed = (out / "help" / "media.txt").read_text().split()
            self.assertEqual(len(listed), 1)
            self.assertIn(f'src="/darkroom/help/media/{listed[0]}"', help_de)
            self.assertIn('id="paint"', help_de)
            self.assertIn('href="/darkroom"', help_de)
            self.assertNotIn("graphs/", help_de)
            self.assertIn("<i>Keep shape</i>", (out / "help" / "darkroom.en.html").read_text())
            self.assertTrue((out / "media" / listed[0]).is_file())
            self.assertIn('src="media/', (out / "darkroom.html").read_text())   # the gallery's own path


class ThinkingOff(unittest.TestCase):
    BODY = {"model": "m", "max_tokens": 100, "thinking": {"type": "disabled"},
            "output_config": {"effort": "high"}, "messages": [{"role": "user", "content": "Hi"}]}

    def test_by_default_it_travels_as_thinking(self):
        chat = ac.messages_to_chat(self.BODY)
        self.assertEqual(chat["thinking"], {"type": "disabled"})
        self.assertNotIn("reasoning_effort", chat)

    def test_an_effort_still_passes_with_thinking_on(self):
        body = dict(self.BODY, thinking={"type": "enabled"})
        self.assertEqual(ac.messages_to_chat(body)["reasoning_effort"], "high")


try:
    import musicvideo                                              # requests
except ImportError:
    musicvideo = None


@unittest.skipIf(musicvideo is None, "musicvideo.py needs requests")
class MusicVideo(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "city.png").write_bytes(b"x")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def plan(self, text, count=4):
        f = self.tmp / "sections.txt"
        f.write_text(text)
        return musicvideo.read_sections(str(f), count, "sing it")

    def test_the_sections_file_is_read_and_filled_up(self):
        plan = self.plan("sing\n# a comment\nscene: a city at night\nsing city.png: eyes closed\n")
        self.assertEqual(plan, [("sing", None, "sing it"), ("scene", None, "a city at night"),
                                ("sing", str(self.tmp / "city.png"), "eyes closed"), ("sing", None, "sing it")])

    def test_a_scene_needs_a_prompt_and_a_picture_must_exist(self):
        for bad in ("scene\n", "dance: x\n", "sing nowhere.png: x\n"):
            with self.assertRaises(SystemExit):
                self.plan(bad)

    def test_the_frames_add_up_to_the_song(self):
        plan = [("sing", None, "p")] * 7
        sections = musicvideo.plan_sections(plan, 31.27, 5, ["a.png", "b.png"], False)
        self.assertEqual(sum(s["frames"] for s in sections), round(31.27 * 24))
        self.assertEqual([s["picture"] for s in sections[:3]], ["a.png", "b.png", "a.png"])
        self.assertEqual(sections[-1]["end"], 31.27)

    def test_scenes_without_a_picture_are_text_only_or_follow(self):
        plan = [("sing", None, "p"), ("scene", None, "city"), ("sing", None, "p")]
        apart = musicvideo.plan_sections(plan, 15, 5, ["a.png", "b.png"], False)
        self.assertEqual([(s["picture"], s["follow"]) for s in apart], [("a.png", False), (None, False), ("b.png", False)])
        along = musicvideo.plan_sections(plan, 15, 5, ["a.png", "b.png"], True)
        self.assertEqual([(s["picture"], s["follow"]) for s in along], [("a.png", False), (None, True), (None, True)])


class Sources(unittest.TestCase):
    def test_the_bundled_recipes_are_complete(self):
        data = json.loads((ROOT / "comfyui" / "sources.json").read_text())
        for key, recipe in data.items():
            if key.startswith("_"):
                continue
            with self.subTest(recipe=key):
                self.assertIn("/", key)                  # <directory>/<name>
                source = "file" if recipe.get("kind") else "shards"
                for field in ("repo", "revision", source, "tensors", "bytes"):
                    self.assertIn(field, recipe)
                self.assertEqual(len(recipe["revision"]), 40)   # a pinned commit

    def test_a_recipe_joins_and_renames_shards(self):
        """build() once went missing unnoticed: every model it would make was
        already there. Two fake shards, joined and renamed without a download."""
        import struct
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            staging = Path(d) / "staging"
            shard_dir = staging / "org" / "repo"
            shard_dir.mkdir(parents=True)
            def shard(path, tensors):
                header, blob = {}, b""
                for name, data in tensors:
                    header[name] = {"dtype": "BF16", "shape": [len(data) // 2], "data_offsets": [len(blob), len(blob) + len(data)]}
                    blob += data
                raw = json.dumps(header).encode()
                path.write_bytes(struct.pack("<Q", len(raw)) + raw + blob)
            shard(shard_dir / "a.safetensors", [("model.x", b"\x01\x00\x02\x00")])
            shard(shard_dir / "b.safetensors", [("model.y", b"\x03\x00")])
            recipe = {"repo": "org/repo", "revision": "0" * 40, "shards": ["a.safetensors", "b.safetensors"],
                      "rename": [["model.", "enc."]], "tensors": 2, "bytes": 6}
            dest = Path(d) / "out.safetensors"
            with mock.patch.object(cm.subprocess, "run", return_value=mock.Mock(returncode=0)):
                self.assertTrue(cm.build("text_encoders/out.safetensors", recipe, dest, staging))
            header, start = cm.read_header(dest)
            self.assertEqual(sorted(header), ["enc.x", "enc.y"])
            raw = dest.read_bytes()
            x = header["enc.x"]["data_offsets"]
            self.assertEqual(raw[start + x[0]:start + x[1]], b"\x01\x00\x02\x00")

    def test_bf16_rounds_to_nearest_even(self):
        import numpy as np
        x = np.array([1.0, 1.00390625, 1.01171875, -2.5], dtype=np.float32)   # halfway cases included
        back = cm.bf16_to_f32(np, cm.f32_to_bf16(np, x).tobytes())
        self.assertEqual(back.tolist(), [1.0, 1.0, 1.015625, -2.5])

    def test_every_bundled_workflow_parses_and_names_its_models(self):
        for path in sorted((ROOT / "comfyui" / "workflows").glob("*.json")):
            with self.subTest(workflow=path.name):
                wf = json.loads(path.read_text())
                if any(n.get("type", "").startswith("Llmctl") for n in wf["nodes"]):
                    continue                                  # llmctl's nodes load no model
                self.assertTrue(cm.refs(wf), "names no models at all")
                for key, urls in cm.refs(wf).items():
                    self.assertTrue(urls, f"{key} has no URL")


class Checksums(unittest.TestCase):
    def test_a_file_is_read_once_and_again_only_when_it_changes(self):
        import hashlib, os
        with tempfile.TemporaryDirectory() as d:
            os.environ["LLMCTL_CHECKSUMS"] = str(Path(d) / "sums.tsv")
            f = Path(d) / "m.safetensors"
            f.write_bytes(b"one")
            self.assertEqual(cm.sha256_files([f])[f], hashlib.sha256(b"one").hexdigest())
            # A cached entry is used as long as size and mtime hold: planted, it is returned.
            cache = Path(d) / "sums.tsv"
            cache.write_text(cache.read_text().replace(hashlib.sha256(b"one").hexdigest(), "cached"))
            self.assertEqual(cm.sha256_files([f])[f], "cached")
            f.write_bytes(b"other")
            self.assertEqual(cm.sha256_files([f])[f], hashlib.sha256(b"other").hexdigest())
            del os.environ["LLMCTL_CHECKSUMS"]


class WaitForSlot(unittest.TestCase):
    """preset: a model counts as loaded once its fresh log says 'listening'."""

    def wait(self, log_text, limit=2):
        import subprocess
        src = (ROOT / "llmctl").read_text()
        fn = "\n".join(re.search(rf"^{f}\(\) \{{\n.*?^\}}$", src, re.M | re.S)[0]
                       for f in ("_log_says_listening", "_wait_for_slot"))
        with tempfile.TemporaryDirectory() as d:
            Path(d, "server-3.log").write_text(log_text)
            return subprocess.run(["bash", "-c", f"PORT_BASE_SERVER=8000 LOG_DIR={d} PID_DIR={d}\n{fn}\n"
                                   f"_wait_for_slot 3 {limit}"], capture_output=True, text=True)

    def test_the_line_counts_wherever_it_is_in_a_short_log(self):
        # qwen-vl: a 3 KB log, the line early in it — once read past and missed
        header = "config\n" * 300
        r = self.wait(header + "0.02.920.013 I srv  llama_server: listening on http://127.0.0.1:8003\n" + "x\n" * 900)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("loaded after 0s", r.stdout)

    def test_llama_cpp_v1_1_line_counts(self):
        # llama.cpp v1.1 logs it from another function
        r = self.wait("0.00.420.399 I srv  server_on_li: listening on http://127.0.0.1:8003\n")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_another_port_does_not_count(self):
        r = self.wait("0.02.920.013 I srv  llama_server: listening on http://127.0.0.1:80031\n", limit=1)
        self.assertEqual(r.returncode, 1)
        self.assertIn("not loaded after 1s", r.stderr)

    def test_an_error_ends_the_wait(self):
        r = self.wait("0.01.000.000 E srv  llama_server: exiting due to model loading error\n", limit=30)
        self.assertEqual(r.returncode, 1)
        self.assertIn("reported an error", r.stderr)


class PresetFailure(unittest.TestCase):
    """preset: a slot that fails is stopped, the ones up before it stay."""

    def test_a_failed_slot_does_not_take_the_healthy_one_down(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for sub in ("config", "data", "state", "models", "xdg"):
                (d / sub).mkdir()
            conf = (ROOT / "examples" / "models.conf").read_text()
            (d / "config" / "models.conf").write_text(conf)
            for f in set(re.findall(r'\$MODELS_DIR/[^"]*\.gguf', conf)):
                p = d / "models" / f[len("$MODELS_DIR/"):]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
            add = re.search(r"^add_preset\(\) \{\n.*?^\}$", (ROOT / "examples" / "presets.conf").read_text(),
                            re.M | re.S)[0]
            (d / "config" / "presets.conf").write_text(add + '\n_preset_name="two"\n_preset_label="test"\n'
                                                       '_preset_entries=(\n  "qwen 71"\n  "qwen-vl 72"\n)\nadd_preset\n')
            # qwen comes up (and answers on its port), qwen-vl fails to load
            stub = d / "data" / "llama.cpp" / "vulkan" / "current" / "llama-server"
            stub.parent.mkdir(parents=True)
            stub.write_text("""#!/bin/bash
while [ $# -gt 0 ]; do case "$1" in --port) port=$2; shift ;; --alias) alias=$2; shift ;; esac; shift; done
if [ "$alias" = qwen-vl ]; then echo "0.01.000.000 E srv  llama_server: exiting due to model loading error"; exit 1; fi
echo "0.02.920.013 I srv  llama_server: listening on http://127.0.0.1:$port"
exec python3 -m http.server --bind 127.0.0.1 "$port" > /dev/null 2>&1
""")
            stub.chmod(0o755)
            env = dict(os.environ, LLMCTL_CONFIG_DIR=str(d / "config"), LLMCTL_DATA_DIR=str(d / "data"),
                       LLMCTL_STATE_DIR=str(d / "state"), LLMCTL_MODELS_DIR=str(d / "models"),
                       XDG_CONFIG_HOME=str(d / "xdg"), LLMCTL_PORT_BASE_SERVER="29000",
                       LLMCTL_PORT_BASE_PROXY="29100")
            llmctl = lambda *a: subprocess.run([str(ROOT / "llmctl"), *a], env=env, capture_output=True,
                                               text=True, timeout=120)
            try:
                r = llmctl("preset", "two", "--wait", "10")
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn("Running: qwen (slot 71)", r.stdout)
                self.assertIn("Missing: qwen-vl (slot 72)", r.stdout)
                status = llmctl("status").stdout
                self.assertIn("Slot 71:", status)
                self.assertNotIn("Slot 72:", status)
            finally:
                llmctl("stop", "71")
                llmctl("stop", "72")


class HfApiRedirect(unittest.TestCase):
    def test_a_renamed_repo_is_followed_for_a_post_too(self):
        import http.server, threading
        seen = []
        class Hub(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                seen.append((self.path, json.loads(body)))
                if self.path.startswith("/api/models/Org/old_name/"):      # the Hub's answer for a renamed repo
                    self.send_response(307)
                    self.send_header("Location", self.path.replace("old_name", "New-Name"))
                    self.end_headers()
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps([{"path": "a.safetensors", "size": 3}]).encode())
        srv = http.server.HTTPServer(("127.0.0.1", 0), Hub)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_port}/api/models/Org/old_name/paths-info/main"
            self.assertEqual(cm.hf_api(url, {"paths": ["a.safetensors"]}), [{"path": "a.safetensors", "size": 3}])
            self.assertEqual(seen, [("/api/models/Org/old_name/paths-info/main", {"paths": ["a.safetensors"]}),
                                    ("/api/models/Org/New-Name/paths-info/main", {"paths": ["a.safetensors"]})])
        finally:
            srv.shutdown()


API = ROOT / "comfyui" / "api"


def api(name):
    return json.loads((API / name).read_text())


@unittest.skipIf(images is None, "images_server needs flask and requests")
class ImageApi(unittest.TestCase):
    def test_every_image_workflow_has_an_api_version(self):
        for path in sorted((ROOT / "comfyui" / "workflows").glob("*.json")):
            if "TTS" in path.name:
                continue
            if any(n.get("type", "") == "LlmctlArtifactCheck" for n in json.loads(path.read_text())["nodes"]):
                continue                                          # calls the image API itself
            nodes = json.loads(path.read_text())["nodes"]
            # a workflow with switches is exported as its variants
            names = [n for n, _ in variants.VARIANTS.get(path.stem, [(path.stem, None)])]
            if any(n.get("type", "").startswith("SaveAudio") for n in nodes):
                for name in names:
                    self.assertTrue((API / "audio" / f"{name.removeprefix('audio/')}.json").exists(),
                                    "run comfyui/export_api.py: music goes to api/audio/")
                continue
            if any(n.get("type", "") in ("Save3DAdvanced", "SaveGLB", "SaveVideo", "SaveWEBM", "SaveAnimatedWEBP") for n in nodes):
                continue                                          # 3D and video, not for the image API
            for name in names:
                with self.subTest(workflow=path.name, api=name):
                    self.assertTrue((API / f"{name}.json").exists(),
                                    "run comfyui/export_api.py and commit what it writes")

    def test_workflow_names(self):
        self.assertEqual(images.slug("FLUX.2 klein 9B T2I (bf16, 4 Schritte)"), ("flux2-klein-9b", "generations"))
        self.assertEqual(images.slug("FLUX.2 klein 9B NSFW Edit (bf16)"), ("flux2-klein-9b-nsfw", "edits"))
        self.assertEqual(images.slug("Qwen-Image 2.1 Heretic T2I (bf16, dpmpp_2m 14)"),
                         ("qwen-image-21-heretic", "generations"))
        self.assertEqual(images.slug("SeedVR2 7B Upscale (fp16)"), ("seedvr2-7b-upscale", "edits"))
        self.assertEqual(images.slug("Qwen-Image 2.1 Canny Control (bf16, dpmpp_2m 14)"), ("qwen-image-21-canny-control", "edits"))
        self.assertEqual(images.slug("Qwen-Image 2.1 Inpaint (bf16, dpmpp_2m 14)"), ("qwen-image-21-inpaint", "edits"))
        self.assertEqual(images.slug("Qwen-Image 2.1 Outpaint Turbo (bf16, 4 Schritte)"), ("qwen-image-21-outpaint-turbo", "edits"))
        self.assertEqual(images.slug("Qwen-Image 2.1 Background Removal (bf16, euler 25)"),
                         ("qwen-image-21-background-removal", "edits"))
        self.assertEqual(images.slug("Qwen-Image 2.1 Detailer (bf16, dpmpp_2m 14)"),
                         ("qwen-image-21-detailer", "edits"))
        self.assertEqual(images.slug("Qwen-Image 2.1 Colorize Turbo (bf16, 4 Schritte)"),
                         ("qwen-image-21-colorize-turbo", "edits"))
        self.assertEqual(images.slug("Z-Image Turbo T2I (bf16, 8 Schritte)"), ("z-image-turbo", "generations"))
        self.assertEqual(images.slug("Z-Image Turbo Canny Control (bf16, 8 Schritte)"), ("z-image-turbo-canny-control", "edits"))
        self.assertEqual(images.slug("Z-Image T2I (bf16, 25 Schritte)"), ("z-image", "generations"))
        self.assertEqual(images.slug("Z-Image Turbo NSFW T2I (bf16, 8 Schritte)"), ("z-image-turbo-nsfw", "generations"))

    def test_layered_takes_a_layer_count(self):
        self.assertEqual(images.slug("Qwen-Image Layered (bf16, 20 Schritte)"), ("qwen-image-layered", "edits"))
        g = api("Qwen-Image Layered (bf16, 20 Schritte).json")
        self.assertIn("layers", images.extras(g))
        images.set_layers(g, "4")
        self.assertEqual({n["inputs"]["layers"] for n in g.values() if n["class_type"] == "EmptyQwenImageLayeredLatentImage"}, {4})
        for bad in (0, 9, "many"):
            with self.subTest(bad), self.assertRaises(images.Refused):
                images.set_layers(g, bad)
        with self.assertRaises(images.Refused):
            images.set_layers(api("Qwen-Image 2.1 Edit (bf16, dpmpp_2m 14).json"), 3)

    def test_layered_control_names_its_object(self):
        name = "Qwen-Image Layered Control (bf16, 20 Schritte)"
        self.assertEqual(images.slug(name), ("qwen-image-layered-control", "edits"))
        g = api(name + ".json")
        self.assertIn("layers", images.extras(g))
        images.set_prompt(g, "the red electric guitar")
        self.assertEqual(g["83:6"]["inputs"]["text"], "the red electric guitar")
        self.assertEqual({n["inputs"]["unet_name"] for n in g.values() if n["class_type"] == "UNETLoader"},
                         {"qwen_image_layered_control_bf16.safetensors"})

    def test_inpaint_crop_repaints_a_crop_and_stitches_it_back(self):
        for name, sl in (("Qwen-Image 2.1 Inpaint Crop (bf16, dpmpp_2m 14)", "qwen-image-21-inpaint-crop"),
                         ("Qwen-Image 2.1 Inpaint Crop Turbo (bf16, 4 Schritte)", "qwen-image-21-inpaint-crop-turbo"),
                         ("Z-Image Turbo Inpaint Crop (bf16, 8 Schritte)", "z-image-turbo-inpaint-crop")):
            with self.subTest(name):
                self.assertEqual(images.slug(name), (sl, "edits"))
                g = api(name + ".json")
                kinds = {n["class_type"] for n in g.values()}
                self.assertIn("InpaintCropImproved", kinds)
                self.assertNotIn("ImageScaleToTotalPixels", kinds)     # the picture keeps its size
                crop = next(n for n in g.values() if n["class_type"] == "InpaintCropImproved")
                self.assertEqual(crop["inputs"]["context_from_mask_extend_factor"], 2.5)
                save = next(n for n in g.values() if n["class_type"] == "SaveImage")
                self.assertEqual(g[save["inputs"]["images"][0]]["class_type"], "InpaintStitchImproved")
                # an API mask replaces the one the picture's transparency gives the crop
                self.assertEqual([(n["class_type"], k) for n, k in images.mask_users(g)], [("InpaintCropImproved", "mask")])

    def test_birefnet_removes_the_background_without_a_prompt(self):
        for name, sl, model in (("BiRefNet Background Removal (general, MIT)", "birefnet-background-removal", "BiRefNet-general"),
                                ("BiRefNet Matting Background Removal (HR, MIT)", "birefnet-matting-background-removal", "BiRefNet-HR-matting")):
            with self.subTest(name):
                self.assertEqual(images.slug(name), (sl, "edits"))
                g = api(name + ".json")
                node = next(n for n in g.values() if n["class_type"] == "BiRefNetRMBG")
                self.assertEqual((node["inputs"]["model"], node["inputs"]["background"]), (model, "Alpha"))
                self.assertFalse(images.set_prompt(g, "anything"))
                wf = json.loads((ROOT / "comfyui" / "workflows" / "BiRefNet Background Removal.json").read_text())
                node = next(n for n in wf["nodes"] if n.get("type") == "BiRefNetRMBG" and n["widgets_values"][0] == model)
                entries = (node.get("properties") or {}).get("models") or []
                # birefnet.py is the node's: it rewrites an import in it on every load
                self.assertEqual({m["name"] for m in entries}, {f"{model}.safetensors", "config.json", "BiRefNet_config.py"})
                self.assertEqual({m["directory"] for m in entries}, {"RMBG/BiRefNet"})
                self.assertTrue(all("/resolve/4d000788a9698c7f8d67c8c6ce2b40c768f5b909/" in m["url"] for m in entries))

    def test_switches_and_their_variants(self):
        wfs = {p.stem: json.loads(p.read_text()) for p in (ROOT / "comfyui" / "workflows").glob("*.json")}
        for ui, vs in variants.VARIANTS.items():
            with self.subTest(ui):
                self.assertIn(ui, wfs)
                titles = {n.get("title") for n in wfs[ui]["nodes"] if n.get("type") == "PrimitiveBoolean"}
                if any(n.get("type") == variants.CHOICE for n in wfs[ui]["nodes"]):
                    titles.add("Steuerung")
                for name, settings in vs:
                    self.assertLessEqual(set(settings), titles, name)
        for ui, wf in wfs.items():                 # a switch without variants would never reach the API
            if ui not in variants.VARIANTS:
                self.assertFalse({n.get("title") for n in wf["nodes"] if n.get("type") == "PrimitiveBoolean"} & variants.SWITCH_TITLES, ui)
        retired = [line.split()[1:] for line in (ROOT / "comfyui" / "retired_workflows.txt").read_text().splitlines()
                   if line and not line.startswith("#")]
        for parts in retired:
            self.assertNotIn(" ".join(parts).removesuffix(".json"), wfs)

    def test_earlier_workflow_versions_are_listed(self):
        # Sync replaces a copy that is an earlier bundled version; without its line
        # a changed workflow would never reach an existing ComfyUI.
        import hashlib, subprocess
        wf_dir = ROOT / "comfyui" / "workflows"
        listed = {tuple(line.split("  ", 1)) for line in (ROOT / "comfyui" / "workflow_versions.txt").read_text().splitlines()
                  if line and not line.startswith("#")}
        for f in sorted(wf_dir.glob("*.json")):
            with self.subTest(f.name):
                self.assertNotIn((hashlib.sha256(f.read_bytes()).hexdigest(), f.name), listed)
                head = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:comfyui/workflows/{f.name}"],
                                      capture_output=True)
                if head.returncode == 0 and head.stdout != f.read_bytes():
                    line = (hashlib.sha256(head.stdout).hexdigest(), f.name)
                    self.assertTrue(line in listed, "add to comfyui/workflow_versions.txt: " + "  ".join(line))

    def test_resolving_a_switch_cuts_the_other_branch(self):
        g = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "a"}},
             "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "b"}},
             "3": {"class_type": "PrimitiveBoolean", "inputs": {"value": False}, "_meta": {"title": "XL"}},
             "4": {"class_type": "ComfySwitchNode", "inputs": {"switch": ["3", 0], "on_false": ["1", 0], "on_true": ["2", 0]}},
             "5": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "seed": 1}},
             "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0]}}}
        on = variants.resolve(g, {"XL": True})
        self.assertEqual(on["5"]["inputs"]["model"], ["2", 0])
        self.assertEqual(sorted(on), ["2", "5", "6"])
        self.assertEqual(variants.canonical(variants.resolve(g, {"XL": False})), variants.canonical(
            {k: g[k] for k in ("1", "6")} | {"5": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "seed": 9}}}))
        with self.assertRaises(KeyError):
            variants.resolve(g, {"Turbo": True})

    def test_tools_are_no_models(self):
        old = vars(images.ARGS).get("api")
        images.ARGS.api = str(API)
        try:
            names = {p.stem for p in images.workflows().values()}
        finally:
            images.ARGS.api = old
        self.assertTrue(images.TOOLS)
        self.assertFalse(images.TOOLS & names)
        self.assertIn("Qwen-Image 2.1 Inpaint (bf16, dpmpp_2m 14)", names)
        for name, entries in (("Florence-2 Caption", {"model.safetensors", "config.json", "generation_config.json",
                                                      "preprocessor_config.json", "tokenizer.json",
                                                      "tokenizer_config.json", "vocab.json"}),
                              ("SAM 3 Select", {"sam3.1_multiplex_fp16.safetensors"})):
            with self.subTest(name):
                wf = json.loads((ROOT / "comfyui" / "workflows" / f"{name}.json").read_text())
                got = [m for n in wf["nodes"] for m in (n.get("properties") or {}).get("models") or []]
                self.assertEqual({m["name"] for m in got}, entries)       # not the .bin twin of the weights
                self.assertTrue(all("/resolve/" in m["url"] and "/main/" not in m["url"] for m in got))
        sam = next(n for n in api("SAM 3 Select.json").values() if n["class_type"] == "SAM3Segment")
        self.assertEqual(sam["inputs"]["output_mode"], "Separate")          # a box per match

    def test_select_makes_the_mask_from_words(self):
        Image = images.Image
        if Image is None:
            self.skipTest("needs Pillow")
        pic = Image.new("RGB", (200, 100), "white"); buf = io.BytesIO(); pic.save(buf, "PNG"); data = buf.getvalue()
        m1 = Image.new("L", (200, 100), 0); m1.paste(255, (20, 20, 40, 40))
        m2 = Image.new("L", (200, 100), 0); m2.paste(255, (150, 50, 160, 60))
        old = images.segments
        try:
            images.segments = lambda d, w: [m1, m2]
            mask = Image.open(io.BytesIO(images.select_mask(data, "the cups", 0))).getchannel("A")
            self.assertEqual((mask.getpixel((30, 30)), mask.getpixel((155, 55)), mask.getpixel((100, 80))), (0, 0, 255))
            grown = Image.open(io.BytesIO(images.select_mask(data, "the cups"))).getchannel("A")
            self.assertEqual(grown.getpixel((40 + images.SELECT_MARGIN // 2, 30)), 0)   # the default margin reaches out
            self.assertEqual(grown.getpixel((100, 5)), 255)
            images.segments = lambda d, w: []
            with self.assertRaises(images.Refused):
                images.select_mask(data, "a giraffe")
        finally:
            images.segments = old
        with self.assertRaises(images.Refused):
            images.segments(data, "  ")
        g = api("Qwen-Image 2.1 Inpaint Crop Turbo (bf16, 4 Schritte).json")
        old_upload = images.upload
        images.upload = lambda d: "x.png"
        try:
            with self.assertRaises(images.Refused):
                images.prepare(g, "p", None, [data], boxes=[[1, 1, 5, 5]], select="the sofa")
        finally:
            images.upload = old_upload

    def test_layered_without_a_prompt_is_described(self):
        seen = {}
        olds = images.load, images.caption, images.run
        images.load = lambda name, kind: api("Qwen-Image Layered (bf16, 20 Schritte).json")
        images.caption = lambda data: "a woman on a street"
        def run(graph):
            seen["prompt"] = [n["inputs"].get("text") for n in graph.values() if n["class_type"] == "CLIPTextEncode"]
            return []
        images.run = run
        old_upload = images.upload
        images.upload = lambda d: "x.png"
        try:
            with images.app.app_context():
                images.respond("qwen-image-layered", "edits", "", None, 1, 1, "b64_json", [b"png"])
            self.assertIn("a woman on a street", seen["prompt"])
            with images.app.app_context():
                images.respond("qwen-image-layered", "edits", "my own", None, 1, 1, "b64_json", [b"png"])
            self.assertIn("my own", seen["prompt"])
        finally:
            images.load, images.caption, images.run = olds
            images.upload = old_upload

    def test_music_requests_fill_each_music_workflow(self):
        old = vars(images.ARGS).get("api")
        images.ARGS.api = str(API)
        try:
            known = images.music_workflows()
        finally:
            images.ARGS.api = old
        self.assertEqual(set(known), {"ace-step-15-xl-turbo", "ace-step-15-turbo", "stable-audio-3-medium", "yue2-text2music"})
        g = json.loads(known["ace-step-15-xl-turbo"].read_text())
        images.set_music(g, "german pop ballad", "[Verse]\nla la", 90, 7, 88, "C major", "de")
        enc = next(n for n in g.values() if n["class_type"] == "TextEncodeAceStepAudio1.5")["inputs"]
        self.assertEqual((enc["tags"], enc["lyrics"], enc["duration"], enc["bpm"], enc["keyscale"], enc["language"]),
                         ("german pop ballad", "[Verse]\nla la", 90, 88, "C major", "de"))
        lat = next(n for n in g.values() if n["class_type"] == "EmptyAceStep1.5LatentAudio")["inputs"]
        self.assertTrue(isinstance(lat["seconds"], list) or lat["seconds"] == 90)
        self.assertTrue(enc["generate_audio_codes"])                # planned unless asked not to
        images.set_music(g, "pop", "[Verse]\nla", 20, plan=False)
        self.assertFalse(enc["generate_audio_codes"])
        kinds = {n["class_type"] for n in g.values()}
        self.assertIn("PreviewAudio", kinds)                        # into temp, not the gallery
        self.assertFalse({k for k in kinds if k.startswith("SaveAudio")})
        self.assertTrue(all(n["inputs"]["seed"] == 7 for n in g.values() if isinstance(n["inputs"].get("seed"), int)))
        y = json.loads(known["yue2-text2music"].read_text())
        images.set_music(y, "indie rock", None, 30)
        vals = {images.title(n): n["inputs"].get("value") for n in y.values() if n["class_type"] == "PrimitiveStringMultiline"}
        self.assertIn("indie rock", vals.values())
        self.assertIn("[Instrumental]", vals.values())
        self.assertEqual(next(n for n in y.values() if n["class_type"] == "YuE2GenerateMusic")["inputs"]["max_duration"], 30)
        a = json.loads(known["stable-audio-3-medium"].read_text())
        images.set_music(a, "a dusty drum loop", None, 10.7)
        rewrites = [n for n in a.values() if "Reprompt" in n.get("_meta", {}).get("title", "")]
        self.assertEqual([n["inputs"]["value"] for n in rewrites], [True])
        images.set_music(a, "a dusty drum loop", None, 10.7, reprompt=False)
        self.assertEqual([n["inputs"]["value"] for n in rewrites], [False])
        self.assertIn(10.7, [n["inputs"].get("value") for n in a.values() if n["class_type"] == "PrimitiveFloat"])
        with self.assertRaises(images.Refused):                      # it does not sing
            images.set_music(json.loads(known["stable-audio-3-medium"].read_text()), "x", "[Verse] words", 30)
        for bad in (2, 301):
            with self.subTest(bad), self.assertRaises(images.Refused):
                images.set_music(json.loads(known["ace-step-15-turbo"].read_text()), "x", None, bad)

    def test_speech_speaks_as_the_bundled_clone_workflow_does(self):
        wf = json.loads((ROOT / "comfyui" / "workflows" / "Qwen3-TTS Stimme klonen (Base 1.7B).json").read_text())
        w = next(n for n in wf["nodes"] if n["type"] == images.SPEECH_NODE)["widgets_values"]
        g = images.speech_graph("Hallo", "voice-frau.wav", "German", 3)
        i = g["2"]["inputs"]
        # widgets: text, model, device, precision, language, ref_text, seed, (control), max_new_tokens,
        # top_p, top_k, temperature, repetition_penalty, x_vector_only, instruct, attention
        self.assertEqual((i["model_choice"], i["device"], i["precision"], i["language"], i["max_new_tokens"], i["top_p"],
                          i["top_k"], i["temperature"], i["repetition_penalty"], i["x_vector_only"], i["attention"]),
                         (w[1], w[2], w[3], w[4], w[8], w[9], w[10], w[11], w[12], w[13], w[15]))
        self.assertEqual((i["target_text"], i["seed"], g["1"]["inputs"]["audio"]), ("Hallo", 3, "voice-frau.wav"))
        self.assertEqual(g["3"]["class_type"], "PreviewAudio")              # into temp, not the gallery
        info = {images.SPEECH_NODE: {}, "LoadAudio": {"input": {"required": {"audio": [
            ["voice-frau.wav", "voice-ich.mp3", "song.wav", "voice-x.txt"], {}]}}}}
        class R:
            def __init__(self, url): self.url = url
            def json(self): return {k: v for k, v in info.items() if self.url.endswith("/" + k)}
        old_get, images.requests.get = images.requests.get, lambda url, **k: R(url)
        old_comfy = getattr(images.ARGS, "comfy", None)
        images.ARGS.comfy = "http://127.0.0.1:9"
        try:
            self.assertEqual(images.speech_voices(), {"frau": "voice-frau.wav", "ich": "voice-ich.mp3"})
            del info[images.SPEECH_NODE]
            self.assertIsNone(images.speech_voices())
        finally:
            images.requests.get = old_get
            images.ARGS.comfy = old_comfy

    def test_a_voice_is_cloned_from_a_recording_or_designed_from_a_description(self):
        import array as arr, base64 as b64, wave
        from unittest import mock
        def wav(seconds, amp):
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
                w.writeframes(arr.array("h", [amp if i % 2 else -amp for i in range(int(48000 * seconds))]).tobytes())
            return buf.getvalue()
        # leveled: quiet and loud recordings come out alike, cut to what a clone needs
        for amp in (300, 20000):
            with wave.open(io.BytesIO(images.leveled(wav(20, amp), keep=images.REFERENCE_KEEP))) as w:
                x = arr.array("h", w.readframes(w.getnframes()))
            self.assertEqual(len(x), 48000 * images.REFERENCE_KEEP)
            self.assertAlmostEqual(max(x) / 32768, 10 ** (-20 / 20), delta=0.01)
        g = images.design_graph("Ältere Frau, warm.", "de", 7)
        i = g["1"]["inputs"]
        self.assertEqual((g["1"]["class_type"], i["language"], i["seed"]), (images.DESIGN_NODE, "German", 7))
        self.assertEqual(i["instruct"], "Ältere Frau, warm. A native German speaker, speaking standard German without an accent.")
        self.assertEqual(i["text"], images.DESIGN_SAMPLES["de"])
        self.assertIn("native French speaker", images.design_graph("x", "fr", 1)["1"]["inputs"]["instruct"])
        self.assertIsNone(images.reference_voice({}, "de"))
        uploads = []
        def as_read(data):                      # voice_wav without ffmpeg (not on CI): it is WAV already
            try:
                with wave.open(io.BytesIO(data)) as w:
                    return data, w.getnframes() / w.getframerate()
            except (wave.Error, EOFError):
                raise images.Refused("that is no audio ffmpeg can read") from None
        with mock.patch.object(images, "upload", side_effect=lambda d, sfx: uploads.append(d) or "llmctl-api/r.wav"), \
                mock.patch.object(images, "voice_wav", side_effect=as_read):
            self.assertEqual(images.reference_voice({"reference_audio": b64.b64encode(wav(4, 1000)).decode()}, "de"),
                             "llmctl-api/r.wav")
            with self.assertRaises(images.Refused):                  # too short to learn a voice from
                images.reference_voice({"reference_audio": b64.b64encode(wav(1, 1000)).decode()}, "de")
            with self.assertRaises(images.Refused):
                images.reference_voice({"reference_audio": "no base64!"}, "de")
        self.assertEqual(len(uploads), 1)
        # a description already designed is not designed again
        old_comfy = getattr(images.ARGS, "comfy", None)
        images.ARGS.comfy = "http://127.0.0.1:9"
        try:
            with mock.patch.object(images.requests, "get", return_value=mock.Mock(status_code=200)) as get, \
                    mock.patch.object(images, "execute") as run:
                name = images.reference_voice({"voice_description": " Ältere Frau "}, "de")
                self.assertEqual(name, images.reference_voice({"voice_description": "ältere frau"}, "de"))
                self.assertNotEqual(name, images.reference_voice({"voice_description": "ältere frau"}, "en"))
            self.assertRegex(name, r"^llmctl-api/design-[0-9a-f]{24}\.wav$")
            run.assert_not_called()
            self.assertEqual(get.call_args.kwargs["params"]["type"], "input")
        finally:
            images.ARGS.comfy = old_comfy

    def test_model_lists_in_both_object_info_formats(self):
        info = {"UNETLoader": {"input": {"required": {"unet_name": [["a.safetensors"], {}]}}},
                "UpscaleModelLoader": {"input": {"required": {"model_name": ["COMBO", {"options": ["x4.safetensors"]}]}}}}
        class R:
            def json(self): return info
        old_get, images.requests.get = images.requests.get, lambda *a, **k: R()
        old_comfy = getattr(images.ARGS, "comfy", None)
        images.ARGS.comfy = "http://127.0.0.1:9"
        images._have.update(at=0.0, files={})
        try:
            files = images.model_files()
        finally:
            images.requests.get = old_get
            images.ARGS.comfy = old_comfy
            images._have.update(at=0.0, files={})
        self.assertEqual(files["unet_name"], {"a.safetensors"})
        self.assertEqual(files["model_name"], {"x4.safetensors"})

    def test_the_2k_upscaler_keeps_its_own_prompt(self):
        self.assertEqual(images.slug("Z-Image Turbo 2K Upscale (bf16, 5 Schritte)"), ("z-image-turbo-2k-upscale", "edits"))
        g = api("Z-Image Turbo 2K Upscale (bf16, 5 Schritte).json")
        images.set_prompt(g, "PROMPT")
        self.assertNotIn("PROMPT", json.dumps(g))
        self.assertIn("masterpiece, 8k", json.dumps(g))

    def test_a_negative_prompt_only_where_guidance_uses_it(self):
        g = api("Z-Image T2I (bf16, 25 Schritte).json")
        self.assertIn("negative_prompt", images.extras(g))
        images.set_negative(g, "NEGATIVE")
        self.assertIn("NEGATIVE", json.dumps(g))
        images.set_prompt(g, "POSITIVE")
        neg = [n for n in g.values() if "Negative" in images.title(n)]
        self.assertEqual(neg[0]["inputs"]["text"], "NEGATIVE")          # the prompt went elsewhere
        turbo = api("Z-Image Turbo T2I (bf16, 8 Schritte).json")       # cfg 1: no negative to steer by
        self.assertNotIn("negative_prompt", images.extras(turbo))
        with self.assertRaises(images.Refused):
            images.set_negative(turbo, "x")
        self.assertEqual(images.extras(api("Z-Image Turbo Inpaint (bf16, 8 Schritte).json")), ["mask", "boxes", "select", "strength"])
        self.assertEqual(images.slug("Qwen-Image 2.1 Pose Inpaint Turbo (bf16, 4 Schritte)"),
                         ("qwen-image-21-pose-inpaint-turbo", "edits"))
        for kind in ("Canny", "Pose", "Depth"):
            with self.subTest(kind=kind):
                g = api(f"Qwen-Image 2.1 {kind} Inpaint Turbo (bf16, 4 Schritte).json")
                self.assertEqual(images.extras(g), ["mask", "boxes", "select", "strength"])

    def test_the_detailer_keeps_its_own_prompts(self):
        g = api("Qwen-Image 2.1 Detailer (bf16, dpmpp_2m 14).json")
        before = sorted(n["inputs"]["prompt"] for n in g.values() if n["class_type"] == "TextEncodeQwenImage21")
        images.set_prompt(g, "PROMPT")
        self.assertNotIn("PROMPT", json.dumps(g))
        self.assertEqual(sorted(n["inputs"]["prompt"] for n in g.values() if n["class_type"] == "TextEncodeQwenImage21"), before)

    def test_each_generation_takes_prompt_size_and_seed(self):
        for path in sorted(API.glob("*T2I*.json")):
            with self.subTest(workflow=path.name):
                g = json.loads(path.read_text())
                self.assertTrue(images.set_prompt(g, "PROMPT"))
                images.set_size(g, "1000x600")
                images.set_seed(g, 1234)
                text = json.dumps(g)
                self.assertIn("PROMPT", text)
                self.assertIn("1008", text)           # rounded to 16
                self.assertIn("608", text)
                self.assertIn(": 1234", text)

    def test_an_edit_is_made_in_the_size_asked_for(self):
        for path in sorted(p for p in API.glob("*Edit*.json")):
            with self.subTest(workflow=path.name):
                g = json.loads(path.read_text())
                switches = [n for n in g.values() if n["class_type"] == "ComfySwitchNode"
                            and g[n["inputs"]["on_true"][0]]["class_type"] in images.LATENT_SIZE]
                images.set_size(g, None)                       # as the picture
                self.assertFalse(any(n["inputs"]["switch"] for n in switches))
                images.set_size(g, "1152x864")
                self.assertTrue(all(n["inputs"]["switch"] for n in switches))
                self.assertIn((1152, 864), [(n["inputs"].get("width"), n["inputs"].get("height")) for n in g.values()
                                            if n["class_type"] in images.LATENT_SIZE])

    def test_text_is_not_written_out_where_comfyui_cannot(self):
        from unittest import mock

        class Stats:
            def __init__(self, *argv):
                self.argv = argv

            def json(self):
                return {"system": {"argv": ["main.py", *self.argv]}}
        with mock.patch.object(images, "ARGS", mock.Mock(comfy="http://x"), create=True):
            for argv, can in (((), True), (("--disable-async-offload",), False)):
                with mock.patch.object(images.requests, "get", return_value=Stats(*argv)):
                    self.assertEqual(images.writes_text(), can)

    def test_an_ambience_is_put_into_english(self):
        import argparse
        import tempfile
        from unittest import mock
        try:
            import numpy  # noqa: F401
        except ImportError:
            pass
        import storyboard
        for text, english in (("steady surf and wind on a wide beach, distant gulls", True), ("Meeresrauschen, Möwen", False),
                              ("leiser Wind in einem Wald", False), ("Regen", False), ("Wind und Wellen", False)):
            self.assertEqual(storyboard.is_english(text), english, text)
        asked = []

        class Answer:
            @staticmethod
            def json():
                return {"choices": [{"message": {"content": "Birdsong, light wind."}}]}

        def post(url, **kw):
            asked.append(kw["json"]["messages"][1]["content"])
            return Answer
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as said:
            b = storyboard.Board.__new__(storyboard.Board)
            b.dir, b.a = Path(tmp), argparse.Namespace(llmctl="llmctl", writer="m", writer_slot=4, writer_port=1)
            with mock.patch.object(storyboard.requests, "post", post), mock.patch.object(storyboard.subprocess, "run") as run:
                b.start_writer = lambda: True
                self.assertEqual([b.english("Vogelgezwitscher") for _ in range(2)], ["Birdsong, light wind."] * 2)
                self.assertEqual(asked, ["Vogelgezwitscher"])                 # once; then as kept
                self.assertEqual(run.call_args[0][0], ["llmctl", "stop", "4"])  # started for it: stopped again
                run.reset_mock()
                b.start_writer = lambda: False                                  # it ran already: left alone
                b.english("Regen")
                run.assert_not_called()
            b.a.llmctl = None
            del b.start_writer
            self.assertEqual(b.english("Donner"), "Donner")
        self.assertIn("not put into English", said.getvalue())

    @unittest.skipIf(shutil.which("ffmpeg") is None, "needs ffmpeg")
    def test_the_storyboards_ambience(self):
        import subprocess
        import tempfile
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("needs numpy")
        sys.path.insert(0, str(ROOT))
        import storyboard
        graphs = []

        class Comfy:
            def run(self, graph, out):
                graphs.append(graph)
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=d=8", str(out)], check=True)
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "v.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=24:d=5", str(video)], check=True)
            b = storyboard.Board.__new__(storyboard.Board)
            b.plan, b.dir, b.workflows, b.comfy = {"ambience": "surf on a beach"}, Path(tmp), API, Comfy()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(b.ambience(video).is_file())
        self.assertEqual(len(graphs), 3)
        for g in graphs:
            values = {n["_meta"]["title"]: n["inputs"].get("value") for n in g.values()}
            self.assertIs(values["Boolean (Enable_Reprompt)"], False)       # ComfyUI#18414
            self.assertGreaterEqual(values["Float (Duration)"], 5 + 1.5)    # its last 1.5 s are silent
            self.assertIn("surf on a beach", values.values())

    def test_a_size_that_is_no_size_is_refused(self):
        with self.assertRaises(images.Refused):
            images.set_size({}, "large")

    def _prepared(self, name, n_images):
        g = api(name)
        images.upload = lambda data: "llmctl-api/x.png"          # no ComfyUI here
        images.prepare(g, "PROMPT", None, [b"png"] * n_images)
        return g

    def _refs_ok(self, g):
        for key, node in g.items():
            for value in node["inputs"].values():
                if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                    self.assertIn(value[0], g, f"{key} points at a node that is gone")

    def test_a_talking_clip_can_end_on_its_picture_in_each_stage(self):
        known = {p.stem: p for p in (ROOT / "comfyui" / "api" / "video").glob("*.json")}
        g = json.loads(known["LTX-2.5 Talking (int8, distilled)"].read_text())
        images.end_on_image(g, 0.7)
        adds = [n for n in g.values() if n["class_type"] == "LTXVAddGuide"]
        crops = {k for k, n in g.items() if n["class_type"] == "LTXVCropGuides"}
        self.assertEqual(len(adds), 2)                                  # both stages
        self.assertTrue(all(n["inputs"]["frame_idx"] == -1 and n["inputs"]["strength"] == 0.7 for n in adds))
        self.assertTrue(all(n["inputs"]["image"][0] == "35" for n in adds))   # the photo, prepared once
        seps = {k for k, n in g.items() if n["class_type"] == "LTXVSeparateAVLatent"}
        for k, n in g.items():                          # the video latent goes on only with the guide cropped
            if k not in crops:
                self.assertFalse(any(v[0] in seps and v[1] == 0 for v in n["inputs"].values() if isinstance(v, list)), k)
        v = json.loads(known["LTX-2.5 Video (int8, distilled)"].read_text())
        if not any(n["class_type"] == "LTXVImgToVideoInplace" for n in v.values()):
            with self.assertRaises(images.Refused):
                images.end_on_image(v, 0.7)

    def test_a_missing_reference_drops_out_of_a_reference_chain(self):
        g = self._prepared("FLUX.2 dev Edit (fp8, 20 Schritte).json", 1)
        self.assertEqual(sum(n["class_type"] == "LoadImage" for n in g.values()), 1)
        self.assertEqual(sum(n["class_type"] == "ReferenceLatent" for n in g.values()), 1)
        self._refs_ok(g)

    def test_a_missing_reference_drops_out_of_qwen_images(self):
        g = self._prepared("Qwen-Image 2.1 Edit (bf16, dpmpp_2m 14).json", 1)
        enc = next(n for n in g.values() if n["class_type"] == "TextEncodeQwenImage21")
        self.assertIn("images.image_1", enc["inputs"])
        self.assertNotIn("images.image_2", enc["inputs"])
        self._refs_ok(g)

    def test_all_references_used_leaves_the_chain_whole(self):
        g = self._prepared("FLUX.2 dev Edit (fp8, 20 Schritte).json", 2)
        self.assertEqual(sum(n["class_type"] == "ReferenceLatent" for n in g.values()), 2)
        self._refs_ok(g)

    def test_too_many_images_are_refused(self):
        with self.assertRaises(images.Refused):
            self._prepared("FLUX.2 klein 9B Edit (bf16).json", 5)

    def test_results_go_to_temp_not_the_gallery(self):
        for path in sorted(API.glob("*.json")):
            if path.stem in images.TOOLS:
                continue                                  # run as they are, outputs read directly
            with self.subTest(workflow=path.name):
                g = json.loads(path.read_text())
                n = len(images.image_nodes(g))
                images.upload = lambda data: "llmctl-api/x.png"
                images.prepare(g, "PROMPT", None, [b"png"] * n if n else None)
                kinds = {x["class_type"] for x in g.values()}
                self.assertIn("PreviewImage", kinds)
                self.assertFalse(kinds & images.SAVE)
                self.assertFalse(kinds & (images.UI_ONLY - {"PreviewImage"}))
                self._refs_ok(g)


def png(w, h, alpha=True):
    """Enough of a PNG for the header checks: signature and IHDR."""
    return (b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR"
            + w.to_bytes(4, "big") + h.to_bytes(4, "big") + bytes([8, 6 if alpha else 2, 0, 0, 0]))


@unittest.skipIf(images is None, "images_server needs flask and requests")
class ImageApiExtras(unittest.TestCase):
    INPAINT = "Qwen-Image 2.1 Inpaint Turbo (bf16, 4 Schritte).json"
    OUTPAINT = "Qwen-Image 2.1 Outpaint (bf16, dpmpp_2m 14).json"
    CONTROL = "Qwen-Image 2.1 Control (bf16, dpmpp_2m 14).json"
    EDIT = "Qwen-Image 2.1 Edit (bf16, dpmpp_2m 14).json"

    def setUp(self):
        images.upload = lambda data: "llmctl-api/x.png"

    def _prepared(self, name, **extra):
        g = api(name)
        images.prepare(g, "PROMPT", None, [png(64, 48)], **extra)
        return g

    def test_each_workflow_names_the_extras_it_takes(self):
        self.assertEqual(images.extras(api(self.INPAINT)), ["mask", "boxes", "select", "strength"])
        self.assertEqual(images.extras(api(self.OUTPAINT)), ["strength", "pad"])
        self.assertEqual(images.extras(api(self.CONTROL)), ["strength"])
        self.assertEqual(images.extras(api(self.EDIT)), [])
        self.assertEqual(images.extras(api("SeedVR2 7B Upscale (fp16).json")), [])  # keeps alpha, redraws nothing

    def test_a_mask_replaces_the_images_transparency(self):
        g = self._prepared(self.INPAINT, mask=png(64, 48))
        key, node = next((k, n) for k, n in g.items() if n["class_type"] == "LoadImageMask")
        self.assertEqual(node["inputs"]["channel"], "alpha")
        slot = images.image_nodes(g)[0]
        self.assertFalse([v for n in g.values() for v in n["inputs"].values() if v == [slot, 1]])
        self.assertTrue([v for n in g.values() for v in n["inputs"].values() if v == [key, 0]])

    def test_a_mask_that_does_not_fit_is_refused(self):
        for mask, why in ((png(64, 64), "size"), (png(64, 48, alpha=False), "alpha"), (b"GIF89a", "not PNG")):
            with self.subTest(why), self.assertRaises(images.Refused):
                self._prepared(self.INPAINT, mask=mask)
        with self.assertRaises(images.Refused):
            self._prepared(self.EDIT, mask=png(64, 48))

    def test_strength_goes_into_the_controlnet(self):
        g = self._prepared(self.CONTROL, strength="0.8")
        self.assertEqual({n["inputs"]["strength"] for n in g.values()
                          if n["class_type"] == "ZImageFunControlnet"}, {0.8})
        for bad in (-0.1, 2.5, "strong"):
            with self.subTest(bad), self.assertRaises(images.Refused):
                self._prepared(self.CONTROL, strength=bad)
        with self.assertRaises(images.Refused):
            self._prepared(self.EDIT, strength=0.5)

    def test_pad_sets_the_sides(self):
        pad = lambda g: next(n["inputs"] for n in g.values() if n["class_type"] == "ImagePadForOutpaint")
        self.assertEqual({pad(self._prepared(self.OUTPAINT, pad=64))[k] for k in ("left", "top", "right", "bottom")}, {64})
        p = pad(self._prepared(self.OUTPAINT, pad='{"top": 128, "feathering": 20}'))
        self.assertEqual((p["left"], p["top"], p["right"], p["bottom"], p["feathering"]), (0, 128, 0, 0, 20))
        for bad in (0, 12, {"up": 64}, {"left": 4096}, {"left": 64, "feathering": -1}, True):
            with self.subTest(bad), self.assertRaises(images.Refused):
                self._prepared(self.OUTPAINT, pad=bad)
        with self.assertRaises(images.Refused):
            self._prepared(self.INPAINT, pad=64)


@unittest.skipIf(images is None or images.Image is None, "images_server needs flask, requests and pillow")
class ImageCheck(unittest.TestCase):
    def test_boxes_make_a_mask_transparent_inside_them(self):
        from PIL import Image
        m = Image.open(io.BytesIO(images.boxes_mask([[10, 10, 20, 20]], (100, 50), margin=5)))
        self.assertEqual(m.size, (100, 50))
        self.assertEqual(m.getpixel((15, 15))[3], 0)        # inside
        self.assertEqual(m.getpixel((6, 6))[3], 0)          # in the margin
        self.assertEqual(m.getpixel((40, 40))[3], 255)      # kept
        m = Image.open(io.BytesIO(images.boxes_mask("[[-50, -50, 500, 10]]", (100, 50), margin=0)))
        self.assertEqual(m.getpixel((99, 0))[3], 0)         # clipped to the picture

    def test_boxes_that_are_no_boxes_are_refused(self):
        for boxes in ([], [[1, 2, 3]], "nonsense", [[1, 2, 3, True]]):
            with self.subTest(boxes), self.assertRaises(images.Refused):
                images.boxes_mask(boxes, (100, 100))
        with self.assertRaises(images.Refused):
            images.boxes_mask([[1, 2, 3, 4]], (100, 100), margin=1000)

    def test_boxes_go_into_the_inpaint_mask_and_not_elsewhere(self):
        from PIL import Image
        buf = io.BytesIO(); Image.new("RGB", (64, 48)).save(buf, "PNG")
        images.upload = lambda data: "llmctl-api/x.png"
        g = api(ImageApiExtras.INPAINT)
        images.prepare(g, "P", None, [buf.getvalue()], boxes=[[1, 1, 9, 9]])
        self.assertIn("LoadImageMask", {n["class_type"] for n in g.values()})
        for extra in ({"boxes": [[1, 1, 9, 9]], "mask": b"x"},):
            with self.assertRaises(images.Refused):
                images.prepare(api(ImageApiExtras.INPAINT), "P", None, [buf.getvalue()], **extra)
        with self.assertRaises(images.Refused):
            images.prepare(api(ImageApiExtras.EDIT), "P", None, [buf.getvalue()], boxes=[[1, 1, 9, 9]])

    def test_a_vision_answer_is_read_in_its_shapes(self):
        obj = '<think>hm</think>```json\n{"artifacts": [{"what": "hand", "fix": "a hand", "bbox_2d": [1, 2, 3, 4]}]}\n```'
        bare = '[{"label": "text", "bbox_2d": [5, 6, 7, 8]}, {"what": "no box"}]'
        self.assertEqual(images.parse_artifacts(obj), [{"what": "hand", "fix": "a hand", "bbox_2d": [1, 2, 3, 4]}])
        self.assertEqual(images.parse_artifacts(bare), [{"what": "text", "fix": "", "bbox_2d": [5, 6, 7, 8]}])
        self.assertEqual(images.parse_artifacts('{"artifacts": []}'), [])
        self.assertIsNone(images.parse_artifacts("I see no problems."))

    def test_boxes_become_pixels_and_whole_picture_ones_remarks(self):
        places, remarks = images.to_pixels([
            {"what": "a", "fix": "", "bbox_2d": [100, 200, 300, 400]},
            {"what": "b", "fix": "", "bbox_2d": [0, 0, 1000, 1000]},
            {"what": "c", "fix": "", "bbox_2d": [900, 900, 1200, 800]}], (2000, 1000))
        self.assertEqual([p["box"] for p in places], [[200, 200, 600, 400], [1800, 800, 2000, 900]])
        self.assertEqual([p["id"] for p in places], [1, 2])
        self.assertEqual([r["what"] for r in remarks], ["b"])
        self.assertEqual(remarks[0]["box"], [0, 0, 2000, 1000])       # still there to use by hand
        places, remarks = images.to_pixels([{"what": "a", "fix": "", "bbox_2d": [100, 200, 300, 400]}],
                                           (2000, 1000), max_area=0.03)
        self.assertEqual((len(places), len(remarks)), (0, 1))         # 4 % of the picture

    def test_max_area_is_a_share(self):
        self.assertEqual(images.area_limit(None), images.WHOLE_SHARE)
        self.assertEqual(images.area_limit("0.1"), 0.1)
        for bad in (0, 1.5, "much"):
            with self.subTest(bad), self.assertRaises(images.Refused):
                images.area_limit(bad)

    def test_without_a_vision_model_a_check_is_refused(self):
        with self.assertRaises(images.Refused):
            images.check(b"png")


@unittest.skipIf(images is None, "images_server needs flask and requests")
class RepairPage(unittest.TestCase):
    def setUp(self):
        self.args = vars(images.ARGS).copy()
        images.ARGS.comfy = "http://127.0.0.1:9"          # nothing listens there
        images.ARGS.vision = ""
        for k in ("vision_slot", "vision_model", "llmctl"):
            setattr(images.ARGS, k, None)
        self.client = images.app.test_client()

    def tearDown(self):
        images.ARGS.__dict__.clear(); images.ARGS.__dict__.update(self.args)

    def test_the_page_groups_boxes_by_the_workflows_crop(self):
        page = (ROOT / "images_repair.html").read_text()
        builder = (ROOT / "comfyui" / "build_control_workflows.py").read_text()
        self.assertEqual(re.search(r"const CROP_CONTEXT = ([\d.]+);", page)[1],
                         re.search(r"^CROP_CONTEXT = ([\d.]+)$", builder, re.M)[1])
        first = re.search(r'<select id="model"><option value="([^"]+)"', page)[1]
        self.assertEqual(first, "qwen-image-21-inpaint-crop-turbo")
        for m in re.findall(r'<option value="(qwen-image-21-inpaint[^"]*)"', page):
            self.assertIn(m, {images.slug(p.stem)[0] for p in (ROOT / "comfyui" / "api").glob("*.json")})

    def test_the_page_finds_places_by_word(self):
        page = (ROOT / "images_repair.html").read_text()
        self.assertIn('id="word"', page)
        self.assertIn('jsonPost("v1/images/select"', page)
        self.assertIn("/v1/images/select", [r.rule for r in images.app.url_map.iter_rules()])

    def test_the_page_is_served(self):
        r = self.client.get("/repair")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Bildreparatur", r.data)

    def test_status_without_a_vision_slot(self):
        j = self.client.get("/repair/status").get_json()
        self.assertEqual(j["vision"]["state"], "down")
        self.assertFalse(j["vision"]["configured"])
        self.assertFalse(j["vision"]["controllable"])
        self.assertFalse(j["comfy"]["up"])

    def test_vision_cannot_be_started_without_llmctl_and_a_slot(self):
        r = self.client.post("/repair/vision", json={"action": "start"})
        self.assertEqual(r.status_code, 400)
        images.ARGS.llmctl, images.ARGS.vision_slot, images.ARGS.vision_model = "/bin/false", 2, "flash"
        self.assertEqual(self.client.post("/repair/vision", json={"action": "reboot"}).status_code, 400)

    def test_only_plain_output_names_are_fetched(self):
        for name in ("../secret.png", "a/b.png", ".hidden.png", ""):
            with self.subTest(name):
                self.assertEqual(self.client.get("/repair/image", query_string={"name": name}).status_code, 400)


@unittest.skipIf(images is None or images.Image is None, "images_server needs flask, requests and pillow")
class WebPush(unittest.TestCase):
    """The message as the browser decrypts it (RFC 8291), and the VAPID token
    as the push service checks it."""

    def setUp(self):
        try:
            import webpush
        except ImportError:
            self.skipTest("no cryptography")
        self.wp = webpush

    def test_the_browser_can_read_the_message(self):
        import os
        import struct
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        wp = self.wp
        ua = ec.generate_private_key(ec.SECP256R1())          # the browser's keys
        ua_pub, auth = wp.raw_public(ua), os.urandom(16)
        body = wp.encrypt("Fertig: Ändern · 62 s".encode(), ua_pub, auth)
        salt, rs, idlen = body[:16], *struct.unpack(">IB", body[16:21])
        as_pub, record = body[21:21 + idlen], body[21 + idlen:]
        self.assertEqual((rs, idlen), (4096, 65))
        shared = ua.exchange(ec.ECDH(), ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), as_pub))
        ikm = wp.hkdf(auth, b"WebPush: info\x00" + ua_pub + as_pub, 32, shared)
        cek = wp.hkdf(salt, b"Content-Encoding: aes128gcm\x00", 16, ikm)
        nonce = wp.hkdf(salt, b"Content-Encoding: nonce\x00", 12, ikm)
        plain = AESGCM(cek).decrypt(nonce, record, None)
        self.assertEqual(plain, "Fertig: Ändern · 62 s".encode() + b"\x02")

    def test_the_vapid_token_verifies_with_the_public_key(self):
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
        wp = self.wp
        with tempfile.TemporaryDirectory() as tmp:
            key = wp.load_key(Path(tmp) / "vapid.pem")
            self.assertEqual(oct((Path(tmp) / "vapid.pem").stat().st_mode & 0o777), "0o600")
            self.assertEqual(wp.public_key(wp.load_key(Path(tmp) / "vapid.pem")), wp.public_key(key))
        header = wp.vapid("https://fcm.googleapis.com/fcm/send/xyz", key, now=1000)
        token, k = re.match(r"vapid t=(\S+), k=(\S+)$", header).groups()
        self.assertEqual(k, wp.public_key(key))
        head, claims, sig = token.split(".")
        self.assertEqual(json.loads(wp.unb64u(claims)),
                         {"aud": "https://fcm.googleapis.com", "exp": 1000 + 12 * 3600, "sub": wp.SUBJECT})
        raw = wp.unb64u(sig)
        pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), wp.unb64u(k))
        pub.verify(encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")),
                   f"{head}.{claims}".encode(), ec.ECDSA(hashes.SHA256()))


class ImageClips(unittest.TestCase):
    """/v1/video/clips: the request into the LTX-2.5 workflows, without ComfyUI."""
    VIDEO = "LTX-2.5 Video (int8, distilled).json"
    FLF = "LTX-2.5 First-Last Frame (int8, distilled).json"

    def setUp(self):
        self.upload = images.upload
        images.upload = lambda data, suffix=".png": "llmctl-api/x" + suffix

    def tearDown(self):
        images.upload = self.upload

    def graph(self, name):
        return json.loads((ROOT / "comfyui" / "api" / "video" / name).read_text())

    def png(self, w, h):
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (w, h)).save(buf, "PNG")
        return buf.getvalue()

    def node(self, g, cls, title):
        return next(n for n in g.values() if n["class_type"] == cls and images.title(n).lower() == title.lower())

    def test_every_clip_workflow_is_bundled(self):
        for stem in images.CLIP_WORKFLOWS.values():
            self.assertTrue((ROOT / "comfyui" / "api" / "video" / f"{stem}.json").is_file(), stem)

    def test_progress_counts_the_steps_that_will_run(self):
        folder = ROOT / "comfyui" / "api" / "video"
        graph = json.loads((folder / "LTX-2.5 Video (int8, distilled).json").read_text())
        kinds = sorted(graph[k]["class_type"] for k in images.steppers(graph))
        self.assertEqual(len(kinds), 2, kinds)                             # its two stages; FILM and SeedVR2 are switched off
        self.assertNotIn("FrameInterpolate", kinds)
        film = json.loads((folder / f"{images.SMOOTH_WORKFLOW}.json").read_text())
        self.assertEqual({film[k]["class_type"] for k in images.steppers(film)}, {"FrameInterpolate"})
        node = lambda state, value=0, most=1: {"state": state, "value": value, "max": most}
        say = lambda nodes: images.progress_of(nodes, {"a", "b"})
        self.assertEqual(say({"x": node("running", 5, 9)}), {"phase": "loading", "share": 0})     # not a step of the work
        self.assertEqual(say({"a": node("running", 2, 8)}), {"phase": "steps", "share": 0.125, "step": 2, "steps": 8})
        self.assertEqual(say({"a": node("finished", 8, 8), "x": node("running")}), {"phase": "steps", "share": 0.5})
        self.assertEqual(say({"a": node("finished"), "b": node("finished")})["phase"], "finishing")

    def test_progress_is_heard_over_the_websocket_and_nothing_depends_on_it(self):
        import socket
        import threading
        from unittest import mock
        heard, ask = [], images.app.test_client()

        def frame(kind, body):
            n = len(body)
            return bytes([0x80 | kind]) + (bytes([n]) if n < 126 else bytes([126]) + n.to_bytes(2, "big") if n < 65536
                                           else bytes([127]) + n.to_bytes(8, "big")) + body
        server = socket.create_server(("127.0.0.1", 0))
        pong = threading.Event()

        def comfy():
            c, _ = server.accept()
            head = b""
            while b"\r\n\r\n" not in head:
                head += c.recv(4096)
            heard.append(head.split(b"\r\n")[0].decode())
            state = {"type": "progress_state", "data": {"nodes": {"1": {"state": "running", "value": 3, "max": 4}}}}
            text = json.dumps(dict(state, pad="x" * 70000)).encode()
            c.sendall(b"HTTP/1.1 101 Switching Protocols\r\n\r\n" + frame(2, b"a preview") + frame(1, b'{"type": "status"}')
                      + bytes([0x01, 5]) + text[:5] + frame(0, text[5:]) + frame(9, b"hi"))
            if c.recv(64) == bytes([0x8a, 0x82, 0, 0, 0, 0]) + b"hi":
                pong.set()

        def work(client, graph, front):
            self.assertIn(client, heard[0])
            self.assertTrue(pong.wait(5))
            seen.append(ask.get("/v1/progress/job-1").get_json())
            return {}
        seen = []
        threading.Thread(target=comfy, daemon=True).start()
        graph = {"1": {"class_type": "KSampler", "inputs": {}}}
        with mock.patch.object(images.ARGS, "comfy", f"http://127.0.0.1:{server.getsockname()[1]}", create=True), \
             mock.patch.object(images, "execute_as", side_effect=work) as run:
            with images.app.test_request_context(headers={"X-Request-Id": "job-1"}):
                images.execute(graph)
            self.assertEqual(seen, [{"phase": "steps", "share": 0.75, "step": 3, "steps": 4}])
            self.assertEqual(ask.get("/v1/progress/job-1").status_code, 404)       # over with the work
            server.close()
            run.side_effect = None
            with images.app.test_request_context(headers={"X-Request-Id": "job-2"}), self.assertLogs(images.app.logger, "WARNING"):
                images.execute(graph)                                      # nobody listens: it runs all the same
            images.execute(graph)                                          # and outside a request
        self.assertEqual(run.call_count, 3)

    def test_smooth_fills_the_film_workflow(self):
        from unittest import mock
        ran = []
        client = images.app.test_client()
        with mock.patch.object(images.ARGS, "api", str(ROOT / "comfyui" / "api"), create=True), \
             mock.patch.object(images, "missing_models", return_value=[]), \
             mock.patch.object(images, "upload", return_value="llmctl-api/x.mp4"), \
             mock.patch.object(images.ARGS, "comfy", "http://comfy", create=True), \
             mock.patch.object(images.requests, "get", side_effect=lambda url, params, timeout: mock.Mock(content=params["filename"].encode())), \
             mock.patch.object(images, "execute", side_effect=lambda g: ran.append(g) or {
                 "4": {"images": [{"filename": "given.mp4", "subfolder": "llmctl-api", "type": "input"}]},      # LoadVideo's own
                 "7": {"images": [{"filename": "made.mp4", "subfolder": "llmctl-api", "type": "output"}]}}):
            r = client.post("/v1/video/smooth", data={"video": (io.BytesIO(b"x"), "a.mp4"), "multiplier": "2"})
            self.assertEqual((r.status_code, r.data), (200, b"made.mp4"))
            self.assertEqual(self.node(ran[0], "LoadVideo", "Load Video")["inputs"]["file"], "llmctl-api/x.mp4")
            for bad in ({}, {"video": (io.BytesIO(b"x"), "a.mp4"), "multiplier": "9"}):
                self.assertEqual(client.post("/v1/video/smooth", data=bad).status_code, 400)

    def test_the_video_edits_fill_their_workflows(self):
        from unittest import mock
        ran = []
        client = images.app.test_client()
        with mock.patch.object(images.ARGS, "api", str(ROOT / "comfyui" / "api"), create=True), \
             mock.patch.object(images, "missing_models", return_value=[]), \
             mock.patch.object(images, "upload", return_value="llmctl-api/x.mp4"), \
             mock.patch.object(images, "made_video", side_effect=lambda g: ran.append(g) or b"made"):
            for what, (name, _) in images.VIDEO_EDITS.items():
                ran.clear()
                video = lambda: {"video": (io.BytesIO(b"x"), "a.mp4")}
                r = client.post(f"/v1/video/{what}", data={**video(), "seed": "7"})
                self.assertEqual((r.status_code, r.data, r.headers["X-Model"], r.headers["X-Seed"]), (200, b"made", name, "7"))
                self.assertEqual(self.node(ran[0], "LoadVideo", "Load Video")["inputs"]["file"], "llmctl-api/x.mp4")
                self.assertEqual([n["inputs"]["noise_seed"] for n in ran[0].values() if n["class_type"] == "RandomNoise"], [7])
                self.assertTrue(self.node(ran[0], "PrimitiveStringMultiline", "Prompt")["inputs"]["value"])        # its own
                client.post(f"/v1/video/{what}", data={**video(), "prompt": "a red boat"})
                self.assertEqual(self.node(ran[1], "PrimitiveStringMultiline", "Prompt")["inputs"]["value"], "a red boat")
                self.assertEqual(client.post(f"/v1/video/{what}", data={}).status_code, 400)
                self.assertEqual(client.post(f"/v1/video/{what}", data={**video(), "seed": "x"}).status_code, 400)
            self.assertEqual(client.post("/v1/video/other", data={"video": (io.BytesIO(b"x"), "a.mp4")}).status_code, 404)

    def test_the_clip_takes_the_pictures_shape(self):
        self.assertEqual(images.clip_size(None, self.png(1280, 720)), (1280, 704))
        self.assertEqual(images.clip_size(None, self.png(3000, 4000)), (832, 1088))
        self.assertEqual(images.clip_size(None), (1280, 704))
        self.assertEqual(images.clip_size("704x1280"), (704, 1280))

    def test_a_picture_comes_to_life_in_both_stages(self):
        g = self.graph(self.VIDEO)
        size = images.set_clip(g, "ltx-25-video", "she waves", [self.png(800, 600)], 3, None, False, 11)
        self.assertEqual(size, (1088, 832))
        self.assertEqual(self.node(g, "PrimitiveInt", "Width")["inputs"]["value"], 1088)
        self.assertEqual(self.node(g, "PrimitiveInt", "Duration")["inputs"]["value"], 3)
        self.assertEqual(self.node(g, "PrimitiveStringMultiline", "Prompt")["inputs"]["value"], "she waves")
        self.assertFalse(self.node(g, "PrimitiveBoolean", "Switch to Text to Video?")["inputs"]["value"])
        self.assertTrue(all(n["class_type"] not in images.UI_ONLY for n in g.values()))
        decoders = [n for n in g.values() if n["class_type"] in ("VAEDecodeTiled", "LTXVAudioVAEDecode")
                    and n["inputs"]["samples"][0] in g and g[n["inputs"]["samples"][0]]["class_type"] == "LTXVSeparateAVLatent"]
        self.assertEqual(len({n["inputs"]["samples"][0] for n in decoders}), 1)

    def test_fast_decodes_the_first_stage(self):
        full, fast = self.graph(self.VIDEO), self.graph(self.VIDEO)
        images.set_clip(full, "ltx-25-video", "p", [self.png(1280, 720)], 5, None, False, 1)
        self.assertEqual(images.set_clip(fast, "ltx-25-video", "p", [self.png(1280, 720)], 5, None, True, 1), (640, 352))
        src = lambda g: {n["inputs"]["samples"][0] for n in g.values() if n["class_type"] == "LTXVAudioVAEDecode"}  # noqa: E731
        self.assertNotEqual(src(full), src(fast))
        # the first stage samples at half of what Width and Height say
        self.assertEqual(self.node(fast, "PrimitiveInt", "Width")["inputs"]["value"], 1280)

    def test_from_a_prompt_alone(self):
        g = self.graph(self.VIDEO)
        self.assertEqual(images.set_clip(g, "ltx-25-video", "a tram", [], 5, "704x1280", False, 1), (704, 1280))
        self.assertTrue(self.node(g, "PrimitiveBoolean", "Switch to Text to Video?")["inputs"]["value"])
        self.assertEqual(self.node(g, "LoadImage", "Load First Frame")["inputs"]["image"], "llmctl-api/x.png")

    def test_first_last_needs_two_pictures_and_is_made_smaller_when_fast(self):
        with self.assertRaises(images.Refused):
            images.set_clip(self.graph(self.FLF), "ltx-25-first-last-frame", "p", [self.png(64, 36)], 5, None, False, 1)
        g = self.graph(self.FLF)
        w, h = images.set_clip(g, "ltx-25-first-last-frame", "p", [self.png(1280, 720)] * 2, 5, None, True, 1)
        self.assertLess(w * h, 1280 * 704 * 0.5)
        self.assertEqual(self.node(g, "PrimitiveInt", "height")["inputs"]["value"], h)

    def test_lengths_outside_the_range_are_refused(self):
        for bad in (0, 11, "x"):
            with self.subTest(bad), self.assertRaises(images.Refused):
                images.set_clip(self.graph(self.VIDEO), "ltx-25-video", "p", [self.png(64, 36)], bad, None, False, 1)

    @staticmethod
    def wav(seconds):
        import wave
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b"\0\0" * int(16000 * seconds))
        return buf.getvalue()

    @unittest.skipIf(shutil.which("ffmpeg") is None, "needs ffmpeg")
    def test_a_picture_speaks_as_long_as_the_voice(self):
        g = self.graph("LTX-2.5 Talking (int8, distilled).json")
        size = images.set_clip(g, "ltx-25-talking", "she speaks", [self.png(720, 1280)], None, None, True, 1,
                               self.wav(3.2))
        self.assertEqual(size, (352, 640))
        self.assertEqual(self.node(g, "LoadAudio", "Voice or song")["inputs"]["audio"], "llmctl-api/x.wav")
        for audio in (None, self.wav(12)):
            with self.subTest(audio=audio and len(audio)), self.assertRaises(images.Refused):
                images.set_clip(self.graph("LTX-2.5 Talking (int8, distilled).json"), "ltx-25-talking", "p",
                                [self.png(64, 64)], None, None, True, 1, audio)
        with self.assertRaises(images.Refused):                  # a voice for a clip that has none
            images.set_clip(self.graph(self.VIDEO), "ltx-25-video", "p", [self.png(64, 64)], 5, None, True, 1,
                            self.wav(2))

    def test_the_endpoint_wants_a_prompt(self):
        images.ARGS.api = str(ROOT / "comfyui" / "api")
        r = images.app.test_client().post("/v1/video/clips", json={"prompt": " "})
        self.assertEqual(r.status_code, 400)


NODES = ROOT / "comfyui" / "nodes"


class ArtifactNode(unittest.TestCase):
    """The helpers of llmctl's ComfyUI node, without ComfyUI."""
    @classmethod
    def setUpClass(cls):
        import importlib.util
        import types
        sys.modules.setdefault("folder_paths", types.ModuleType("folder_paths"))
        spec = importlib.util.spec_from_file_location("llmctl_nodes", NODES / "llmctl_nodes" / "__init__.py")
        cls.n = importlib.util.module_from_spec(spec)
        try:
            with warnings.catch_warnings():                   # torch's ROCm build is chatty
                warnings.simplefilter("ignore")
                spec.loader.exec_module(cls.n)                # numpy, torch, pillow, requests
        except ImportError as e:
            raise unittest.SkipTest(f"the node needs {e.name}")

    def test_the_mask_covers_the_grown_boxes(self):
        m = self.n.mask_of([[10, 10, 20, 20]], 5, (100, 50))
        self.assertEqual(m.shape, (50, 100))
        self.assertEqual((m[5, 5], m[24, 24], m[26, 26], m[40, 90]), (1.0, 1.0, 0.0, 0.0))

    def test_the_repair_prompt_joins_the_fixes_once(self):
        a = [{"fix": "a hand"}, {"fix": "a hand"}, {"fix": " a cup "}, {"fix": ""}]
        self.assertEqual(self.n.repair_prompt("a kitchen", a), "a kitchen. a hand; a cup")
        self.assertEqual(self.n.repair_prompt("", a), "a hand; a cup")
        self.assertEqual(self.n.repair_prompt("A kitchen.", [{"fix": "A hand."}, {"fix": "A cup."}]),
                         "A kitchen. A hand; A cup")

    def test_joined_clips_take_comfyuis_types(self):
        types = self.n.LlmctlJoinClips.INPUT_TYPES()
        inputs = {**types["required"], **types["optional"]}
        self.assertEqual({v[0] for k, v in inputs.items() if k.startswith("images_")}, {"IMAGE"})
        self.assertEqual({v[0] for k, v in inputs.items() if k.startswith("audio_")}, {"AUDIO"})

    def test_joins_are_crossfaded_without_a_dip(self):
        import torch
        rate, fps = 48000, 24
        n = round(121 * rate / fps)
        frame = rate // fps
        # Two clips of the same level, clip 2 a sign flip of clip 1: a hard cut
        # steps from +1 to -1; a crossfade in the shared frame passes smoothly.
        clips = {"images_1": torch.zeros(121, 4, 4, 3), "audio_1": {"waveform": torch.ones(1, 2, n), "sample_rate": rate},
                 "images_2": torch.zeros(121, 4, 4, 3), "audio_2": {"waveform": -torch.ones(1, 2, n), "sample_rate": rate}}
        hard = self.n.LlmctlJoinClips().join(fps, 0.0, **clips)[1]["waveform"]
        soft = self.n.LlmctlJoinClips().join(fps, 0.04, **clips)[1]["waveform"]
        self.assertEqual(hard.shape, soft.shape)                       # the length, and with it the sync, stays
        at = n                                                         # clip 2's kept sound begins here
        self.assertEqual((hard[0, 0, at - 1].item(), hard[0, 0, at].item()), (1.0, -1.0))
        self.assertTrue(torch.equal(hard[..., :at - frame], soft[..., :at - frame]))   # only the shared frame changes
        self.assertTrue(torch.equal(hard[..., at:], soft[..., at:]))
        self.assertLess(soft[0, 0, at - frame - 1:at + 1].diff().abs().max().item(), 0.01)
        # equal power: two sounds of the same level do not dip
        same = dict(clips, audio_2={"waveform": torch.ones(1, 2, n), "sample_rate": rate})
        level = self.n.LlmctlJoinClips().join(fps, 0.04, **same)[1]["waveform"][0, 0, at - frame:at]
        self.assertGreaterEqual(level.min().item(), 0.99)

    def test_videocheck_finds_a_jump_a_halt_and_a_freeze(self):
        import importlib
        vc = importlib.import_module("videocheck")
        import numpy as np
        # 10 s at 24 fps: steady movement, one frame that snaps over at 2.5 s, a
        # planned cut at 5 s, then movement that stops dead at 7 s and stays still
        move = np.full(240, 0.4)
        rest = np.full(240, 1.0)
        rest[59] = 9.0
        rest[119] = 60.0
        move[168:] = 0.02
        found, _ = vc.events(move, rest, 24, {120})
        kinds = [(e["kind"], e["frame"]) for e in found]
        self.assertIn(("jump", 60), kinds)
        self.assertNotIn(("jump", 120), kinds)                  # the cut is left out
        self.assertTrue(any(k == "halt" and 160 <= f <= 174 for k, f in kinds), kinds)
        self.assertTrue(any(k == "freeze" for k, f in kinds), kinds)
        # the last frames of a clip before a planned cut belong to the cut
        rest2 = np.full(240, 1.0)
        rest2[117] = 9.0                                         # frame 118, two before the cut at 120
        found2, _ = vc.events(np.full(240, 0.4), rest2, 24, {120})
        self.assertEqual([e for e in found2 if e["kind"] == "jump"], [])
        # a planned dissolve in the layout counts as planned, every frame of it
        import json as _json, tempfile, os
        with tempfile.TemporaryDirectory() as d:
            v = os.path.join(d, "x.mp4")
            open(v + ".layout.json", "w").write(_json.dumps({"joins": [121, 217], "cuts": [], "dissolves": [[200, 18]]}))
            joins, cuts = vc.layout_of(v)
            self.assertEqual(joins, [121, 217])
            self.assertTrue(set(range(200, 219)) <= set(cuts))
        self.assertEqual(vc.where(60, [121, 217]), "clip 1")
        self.assertEqual(vc.where(122, [121, 217]), "join 1/2")

    def test_a_cut_keeps_every_frame_and_does_not_fade(self):
        import torch
        rate, fps = 48000, 24
        n = round(121 * rate / fps)
        clips = {}
        for i in (1, 2, 3):
            clips[f"images_{i}"] = torch.full((121, 4, 4, 3), float(i))
            clips[f"audio_{i}"] = {"waveform": torch.full((1, 2, n), float(i)), "sample_rate": rate}
        images, audio = self.n.LlmctlJoinClips().join(fps, 0.04, cut_3=True, **clips)
        wave = audio["waveform"]
        self.assertEqual(images.shape[0], 121 + 120 + 121)            # clip 3 starts on its own picture
        self.assertEqual(images[241, 0, 0, 0].item(), 3.0)
        self.assertEqual(wave.shape[-1], round(images.shape[0] * rate / fps))
        at = round(241 * rate / fps)                                   # clip 3's sound from its first sample on
        self.assertEqual((wave[0, 0, at - 1].item(), wave[0, 0, at].item()), (2.0, 3.0))
        self.assertNotIn(wave[0, 0, n - rate // fps // 2].item(), (1.0, 2.0))   # the join 1|2 is still crossfaded

    def test_joined_clips_keep_the_sound_on_the_pictures(self):
        import torch
        rate, fps = 48000, 24
        # Three 5 s clips (121 frames each), their sound a little long, short and
        # in mono; each sample holds its clip's number, so a join shows up.
        lengths = [round(121 * rate / fps) + 700, round(121 * rate / fps) - 900, round(121 * rate / fps)]
        clips = {}
        for i, (n, ch) in enumerate(zip(lengths, (2, 2, 1)), 1):
            clips[f"images_{i}"] = torch.full((121, 8, 8, 3), float(i))
            clips[f"audio_{i}"] = {"waveform": torch.full((1, ch, n), float(i)), "sample_rate": rate}
        images, audio = self.n.LlmctlJoinClips().join(fps, **clips)
        wave = audio["waveform"]
        self.assertEqual(images.shape[0], 121 + 120 + 120)            # the repeated start frames dropped
        self.assertEqual(wave.shape, (1, 2, round(images.shape[0] * rate / fps)))
        clip2 = round(121 * rate / fps)                                # where clip 2's second frame begins
        self.assertEqual((wave[0, 0, clip2 - 1].item(), wave[0, 0, clip2].item()), (1.0, 2.0))
        clip3 = round(241 * rate / fps)
        # clip 2 came out 900 samples short: silence up to clip 3, which is mono made stereo
        self.assertEqual((wave[0, 1, clip3 - 1].item(), wave[0, 1, clip3].item()), (0.0, 3.0))


import hashlib
import hf_parts                                                   # comfyui_models: stdlib only


class Parts(unittest.TestCase):
    """Byte parts on the Hub: joined, checked, recorded, deleted — without the Hub."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.data = [b"A" * 1000, b"B" * 700]
        self.names = ["m.Q6_K.gguf.part1of2", "m.Q6_K.gguf.part2of2"]
        self.hub = {n: {"size": len(d), "sha256": hashlib.sha256(d).hexdigest()} for n, d in zip(self.names, self.data)}
        hf_parts.hub_files = lambda repo, revision="main": (self.hub, "c0ffee")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write_parts(self):
        for n, d in zip(self.names, self.data):
            (self.tmp / n).write_bytes(d)
        meta = self.tmp / ".cache" / "huggingface" / "download"
        meta.mkdir(parents=True, exist_ok=True)
        for n in self.names:
            (meta / (n + ".metadata")).write_text("x")

    def test_complete_sets_only_and_never_split_ggufs(self):
        g = hf_parts.groups(["a.gguf.part1of2", "a.gguf.part2of2", "b.gguf.part1of3", "b.gguf.part3of3",
                             "c-00001-of-00002.gguf", "c-00002-of-00002.gguf"])
        self.assertEqual(g, {"a.gguf": ["a.gguf.part1of2", "a.gguf.part2of2"]})

    def test_join_checks_writes_the_companion_and_deletes_the_parts(self):
        self.write_parts()
        with contextlib.redirect_stdout(io.StringIO()):
            hf_parts.cmd_join("org/repo", str(self.tmp))
        joined = self.tmp / "m.Q6_K.gguf"
        self.assertEqual(joined.read_bytes(), b"".join(self.data))
        c = json.loads((self.tmp / "m.Q6_K.gguf.parts.json").read_text())
        self.assertEqual(c["sha256"], hashlib.sha256(b"".join(self.data)).hexdigest())
        self.assertEqual([p["name"] for p in c["parts"]], self.names)
        self.assertEqual(c["revision"], "c0ffee")
        self.assertFalse(any((self.tmp / n).exists() for n in self.names))
        self.assertFalse(list((self.tmp / ".cache").rglob("*.metadata")))

    def test_a_made_file_records_its_sources_and_is_made_again(self):
        # Two Q8_0 shards on the Hub, quantized down here; a stand-in for
        # llama-quantize copies its input, so the output is known.
        shards = {"m-Q8_0-00001-of-00002.gguf": b"Q" * 900, "m-Q8_0-00002-of-00002.gguf": b"R" * 400}
        self.hub = {n: {"size": len(d), "sha256": hashlib.sha256(d).hexdigest()} for n, d in shards.items()}
        for n, d in shards.items():
            (self.tmp / n).write_bytes(d)
        tool = self.tmp / "fake-quantize"
        tool.write_text('#!/bin/sh\ncp "$2" "$3"\n')
        tool.chmod(0o755)
        os.environ["LLAMA_QUANTIZE"] = str(tool)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                hf_parts.cmd_derive("org/repo", str(self.tmp), "m-Q5_K_M.gguf", "Q5_K_M")
            c = json.loads((self.tmp / "m-Q5_K_M.gguf.parts.json").read_text())
            self.assertEqual(c["derive"]["quantize"], "Q5_K_M")
            self.assertEqual([p["name"] for p in c["parts"]], sorted(shards))
            self.assertEqual((self.tmp / "m-Q5_K_M.gguf").read_bytes(), b"Q" * 900)   # from the first shard
            self.assertFalse(any((self.tmp / n).exists() for n in shards))              # the sources are gone
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                hf_parts.cmd_excludes("org/repo", str(self.tmp))
                hf_parts.cmd_check("org/repo", str(self.tmp))
            self.assertIn("m-Q8_0-00001-of-00002.gguf", out.getvalue())                 # not fetched again
            self.assertIn("current\tm-Q5_K_M.gguf\t2 file(s)\tmade (Q5_K_M) from", out.getvalue())
            # The Hub changes; download fetches the new sources; join makes it again.
            shards = {"m-Q8_0-00001-of-00002.gguf": b"S" * 950, "m-Q8_0-00002-of-00002.gguf": b"T" * 400}
            self.hub = {n: {"size": len(d), "sha256": hashlib.sha256(d).hexdigest()} for n, d in shards.items()}
            for n, d in shards.items():
                (self.tmp / n).write_bytes(d)
            with contextlib.redirect_stdout(io.StringIO()):
                hf_parts.cmd_join("org/repo", str(self.tmp))
            self.assertEqual((self.tmp / "m-Q5_K_M.gguf").read_bytes(), b"S" * 950)
            self.assertFalse(any((self.tmp / n).exists() for n in shards))
        finally:
            del os.environ["LLAMA_QUANTIZE"]

    def test_a_second_repo_in_the_directory_does_not_see_the_parts(self):
        # A vision projector from another repo lands beside the joined model;
        # checking that repo must not report the model's parts as changed.
        self.write_parts()
        with contextlib.redirect_stdout(io.StringIO()):
            hf_parts.cmd_join("org/repo", str(self.tmp))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hf_parts.cmd_check("org/mmproj", str(self.tmp))
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(len(hf_parts.companions(self.tmp, "org/repo")), 1)

    def test_an_existing_joined_file_is_adopted_when_it_matches(self):
        self.write_parts()
        joined = self.tmp / "m.Q6_K.gguf"
        joined.write_bytes(b"".join(self.data))
        ino = joined.stat().st_ino
        with contextlib.redirect_stdout(io.StringIO()) as out:
            hf_parts.cmd_join("org/repo", str(self.tmp))
        self.assertIn("already joined", out.getvalue())
        self.assertEqual(joined.stat().st_ino, ino)                 # not rewritten
        self.assertFalse((self.tmp / self.names[0]).exists())

    def test_a_part_that_differs_from_the_hub_is_kept(self):
        self.write_parts()
        self.hub[self.names[1]]["sha256"] = "0" * 64
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            hf_parts.cmd_join("org/repo", str(self.tmp))
        self.assertTrue(all((self.tmp / n).exists() for n in self.names))
        self.assertFalse((self.tmp / "m.Q6_K.gguf.parts.json").exists())

    def test_excludes_and_check_follow_the_hub(self):
        self.write_parts()
        with contextlib.redirect_stdout(io.StringIO()):
            hf_parts.cmd_join("org/repo", str(self.tmp))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            hf_parts.cmd_excludes("org/repo", str(self.tmp))
        self.assertEqual(out.getvalue().split(), self.names)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            hf_parts.cmd_check("org/repo", str(self.tmp))
        self.assertTrue(out.getvalue().startswith("current\tm.Q6_K.gguf\t2"))
        self.hub[self.names[0]]["sha256"] = "1" * 64              # a new upload on the Hub
        with contextlib.redirect_stdout(io.StringIO()) as out:
            hf_parts.cmd_excludes("org/repo", str(self.tmp))
        self.assertEqual(out.getvalue(), "")                       # download fetches them again
        with contextlib.redirect_stdout(io.StringIO()) as out:
            hf_parts.cmd_check("org/repo", str(self.tmp))
        self.assertTrue(out.getvalue().startswith("changed"))


if __name__ == "__main__":
    unittest.main(verbosity=2)


import llama_builds as lb                                          # noqa: E402


class LlamaBuilds(unittest.TestCase):
    def test_gpu_targets(self):
        self.assertEqual([lb.gfx_name(v) for v in (110501, 100300, 90010, 120001)],
                         ["gfx1151", "gfx1030", "gfx90a", "gfx1201"])
        with tempfile.TemporaryDirectory() as d:
            for node, v in (("0", 0), ("1", 110501)):
                Path(d, node).mkdir()
                Path(d, node, "properties").write_text(f"cpu_cores_count 16\ngfx_target_version {v}\n")
            self.assertEqual(lb.gfx(d), "gfx1151")

    def test_the_rocm_zip_for_a_target_or_its_family(self):
        assets = [{"name": f"llama-b1330-ubuntu-rocm-{t}-x64.zip"} for t in ("gfx103X", "gfx110X", "gfx1150", "gfx1151", "gfx120X")]
        assets.append({"name": "llama-b1330-windows-rocm-gfx1151-x64.zip"})
        pick = lambda t: (lb.lemonade_asset(assets, t) or {}).get("name")
        self.assertEqual(pick("gfx1151"), "llama-b1330-ubuntu-rocm-gfx1151-x64.zip")
        self.assertEqual(pick("gfx1032"), "llama-b1330-ubuntu-rocm-gfx103X-x64.zip")
        self.assertIsNone(pick("gfx942"))


import watch                                                        # noqa: E402


class Watch(unittest.TestCase):
    def test_versions_and_awaited_templates(self):
        self.assertGreater(watch.version_key("2.10"), watch.version_key("2.9"))
        self.assertGreater(watch.version_key("3"), watch.version_key("2.5"))
        with tempfile.TemporaryDirectory() as d:
            t = Path(d, "templates"); t.mkdir()
            for n in ("video_ltx2_5_i2v", "video_ltx2_5_ia2v"):
                (t / f"{n}.json").write_text("{}")
            conf = Path(d, "watch.conf")
            conf.write_text("# comment\ntemplate ^video_ltx2_5_.*ia2v #43 talking avatar\n"
                            "template ^video_ltx2_5_.*id_lora #45 identity\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = watch.main(str(conf), str(t))
            self.assertEqual(rc, 1)
            self.assertIn("#43: ComfyUI has video_ltx2_5_ia2v", out.getvalue())
            self.assertIn("#45: waiting", out.getvalue())

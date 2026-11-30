"""Every way a subagent run ends hands a summary back to the parent.

A real parent ``ai`` task spawns a real subagent (json driver, in-process). ``call_llm`` is a
scripted model: no network. The parent spawns the subagent, then reads the tool result it got.
"""
import json
import shutil
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from secator.definitions import ADDONS_ENABLED

_USAGE = {"tokens": 10, "prompt_tokens": 5, "completion_tokens": 5, "cost": 0.0}


def _call(n, name, args):
	tc = SimpleNamespace(id=f"call_{n}", type="function",
	                     function=SimpleNamespace(name=name, arguments=json.dumps(args)))
	return {"content": "", "tool_calls": [tc], "usage": _USAGE, "finish_reason": "tool_calls"}


class ScriptedModel:
	"""Stands in for ``call_llm``. The parent spawns one subagent then stops; ``child`` plays
	the subagent's turns (``turn`` = number of assistant turns so far)."""

	def __init__(self, child):
		self.child = child
		self.calls = 0
		self.handback = None

	def __call__(self, messages, model, temp, api_base, api_key, tools=None):
		self.calls += 1
		turn = sum(1 for m in messages if m.get("role") == "assistant")
		if "<subagent>" in messages[0]["content"]:
			step = self.child(turn)
			if isinstance(step, Exception):
				raise step
			return _call(self.calls, *step)
		if turn == 0:
			return _call(self.calls, "run_subagent", {
				"objective": "Check the login page", "targets": ["app.example.com"],
				"description": "Check login", "mode": "exploit"})
		tool = [m for m in messages if m.get("role") == "tool"]
		self.handback = tool[-1]["content"] if tool else None
		return _call(self.calls, "stop", {"reason": "parent done"})


@unittest.skipUnless(ADDONS_ENABLED['ai'], 'ai addon not installed')
class TestSubagentHandback(unittest.TestCase):

	def setUp(self):
		from secator.config import CONFIG
		self.reports = tempfile.mkdtemp()
		self._reports_before = CONFIG.dirs.reports
		CONFIG.dirs.reports = Path(self.reports)

	def tearDown(self):
		from secator.config import CONFIG
		CONFIG.dirs.reports = self._reports_before
		shutil.rmtree(self.reports, ignore_errors=True)

	def _run(self, child, max_iterations=3):
		from secator.tasks.ai import ai as AiTask
		model = ScriptedModel(child)
		with ExitStack() as stack:
			stack.enter_context(patch("secator.tasks.ai.call_llm", model))
			stack.enter_context(patch("secator.tasks.ai.init_llm", lambda **k: None))
			stack.enter_context(patch("secator.ai.tools._runner._gather_subagent_evidence", return_value=""))
			stack.enter_context(patch.object(AiTask, "_verify_model", lambda self: iter(())))
			task = AiTask(["app.example.com"], prompt="test app.example.com", mode="scan", model="gpt-4o",
			              api_key="test", interactive=False, dangerous=True, driver="json", sensitive=False,
			              max_iterations=max_iterations, sync=True, print_item=False, print_line=False, quiet=True)
			list(task)
		self.assertIsNotNone(model.handback, "the parent never got the subagent's tool result")
		return model.handback

	def test_stop_reason_is_the_summary(self):
		handback = self._run(lambda turn: ("stop", {"reason": "Login is vulnerable to SQLi, exploited"}))
		self.assertIn("Login is vulnerable to SQLi, exploited", handback)
		self.assertNotIn("without a summary", handback)

	def test_turn_cap_hands_back_its_findings(self):
		def child(turn):
			if turn == 0:
				return ("add_finding", {"_type": "vulnerability", "name": "Weak login", "severity": "high",
				                        "matched_at": "http://app.example.com/login"})
			return ("query_workspace", {"query": {"_type": "vulnerability"}})
		handback = self._run(child, max_iterations=2)
		self.assertIn("without a summary", handback)
		self.assertIn("Weak login", handback)
		self.assertIn("add_finding", handback)

	def test_model_error_is_handed_back(self):
		handback = self._run(lambda turn: RuntimeError("provider exploded"))
		self.assertIn("without a summary", handback)
		self.assertIn("provider exploded", handback)


if __name__ == "__main__":
	unittest.main()

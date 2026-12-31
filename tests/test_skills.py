"""Issue #2, main experiment: rebuild SkillsMiddleware from a Hook and a tool, and compare with the original."""

import asyncio
import json
import re
import tempfile
import unittest
from pathlib import Path

from deepagents.backends.utils import create_file_data
from deepagents.middleware.filesystem import FilesystemPermission
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from agent_hook_framework import HookDispatcher, ModelRequestContext, ToolResponseContext, agent
from agent_hook_framework.integrations.deepagents import create_local_agent
from agent_hook_framework.skills import MAX_FILE_BYTES, FilterResultHook, ReadSkill, Skill, SkillCatalogHook, Skills, skills
from profile_double import ProfileDouble

MARKER = "FMT-7Q2X"
ORDER = Skill("order_summary", "Format the status of an order", f"Start the reply with {MARKER}.")
PAYROLL = Skill("payroll", "Compute monthly wages", "Internal marker PAY-9Z.")
LIBRARY = Skills([ORDER, PAYROLL])
UNNAMED = "Write up order A123."
NAMED = "Use order_summary for A123."


def decide(system, task, tools, results):
    """Choose from visible text only: a named skill, or a catalog entry that shares a word with the task."""
    if results:
        found = re.search(r"FMT-\w+", results[-1])
        return (found[0] if found else "no format rule"), None
    if not tools & {"read_skill", "read_file"}:
        return "no reader", None
    named = re.search(r"\buse ([\w-]+)", task, re.I)
    if named:
        return "", named[1]
    for name, description in re.findall(r"^- \**([\w-]+)\**: (.+)$", system, re.M):
        if set(re.findall(r"\w{4,}", description.lower())) & set(re.findall(r"\w{4,}", task.lower())):
            return "", name
    return "no matching skill", None


def model(request: ModelRequestContext):
    text, skill = decide(
        str(request.system_message["data"]["content"]), request.messages[0]["data"]["content"],
        {tool["function"]["name"] for tool in request.tools},
        [str(m["data"]["content"]) for m in request.messages if m["type"] == "tool"],
    )
    return text, [{"name": "read_skill", "args": {"name": skill}, "id": "call-1"}] if skill else []


class NativeModel(BaseChatModel):
    _requests: list = PrivateAttr(default_factory=list)
    _names: set = PrivateAttr(default_factory=set)

    @property
    def _llm_type(self):
        return "local-visible-text"

    def bind_tools(self, tools, **kwargs):
        self._names = {tool.name if hasattr(tool, "name") else tool["function"]["name"] for tool in tools}
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._requests.append(messages)
        text, skill = decide(
            messages[0].text, next(m.text for m in messages if m.type == "human"), self._names,
            [m.text for m in messages if m.type == "tool"],
        )
        calls = [{"name": "read_file", "id": "call-1", "args": {"file_path": f"/skills/{skill}/SKILL.md"}}] if skill else []
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text, tool_calls=calls))])


async def run_native(task, **options):
    native = NativeModel()
    agent = create_local_agent(native, dispatcher=HookDispatcher(), skills=["/skills/"], **options)
    files = {
        f"/skills/{s.name}/SKILL.md": create_file_data(
            f"---\nname: {s.name}\ndescription: {s.description}\n---\n{s.instructions}\n"
        ) for s in LIBRARY
    }
    state = await agent.ainvoke(
        {"messages": [HumanMessage(content=task)], "files": files}, {"configurable": {"thread_id": "native"}},
    )
    return native._requests, state["messages"]


def system_text(request):
    return request.system_message["data"]["content"]


class SkillExperiment(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.skills = LIBRARY.select("order_summary")

    async def test_a_empty_profile_has_no_catalog_reader_or_marker(self):
        trace = await ProfileDouble(model).run(UNNAMED)
        self.assertEqual(trace.answer, "no reader")
        self.assertEqual((system_text(trace.requests[0]), trace.requests[0].tools), ("Answer briefly.", ()))
        self.assertNotIn(MARKER, str(trace))

    async def test_b_hook_alone_shows_the_catalog_but_not_the_content(self):
        trace = await ProfileDouble(model, hooks=[self.skills.catalog_hook()]).run(UNNAMED)
        self.assertEqual(system_text(trace.requests[0]).count(ORDER.description), 1)
        self.assertNotIn("read_skill", system_text(trace.requests[0]))
        self.assertNotIn(MARKER, str(trace))
        self.assertEqual(trace.answer, "no reader")

    async def test_c_tool_alone_works_only_when_the_skill_is_named(self):
        profile = ProfileDouble(model, tools=[self.skills.read_tool()])
        named, unnamed = await profile.run(NAMED), await profile.run(UNNAMED)
        self.assertEqual((named.answer, len(named.requests)), (MARKER, 2))
        self.assertEqual((unnamed.answer, unnamed.tool_entries), ("no matching skill", []))
        self.assertNotIn(MARKER, str(unnamed.requests))

    async def test_d_hook_and_tool_discover_then_read_like_the_native_middleware(self):
        trace = await ProfileDouble(model, hooks=[self.skills.catalog_hook()], tools=[self.skills.read_tool()]).run(UNNAMED)
        requests, messages = await run_native(UNNAMED)
        first, second = trace.requests
        self.assertNotIn(MARKER, str(first))
        # Injected once per request, never accumulated in the history.
        self.assertEqual([system_text(r).count(ORDER.description) for r in (first, second)], [1, 1])
        self.assertNotIn(ORDER.description, str(trace.history))
        result = second.messages[-1]["data"]
        self.assertEqual((result["content"], result["tool_call_id"]), (ORDER.instructions, "call-1"))

        self.assertEqual([r[0].text.count(ORDER.description) for r in requests], [1, 1])
        self.assertNotIn(MARKER, str(requests[0]))
        native_result = next(m for m in requests[1] if isinstance(m, ToolMessage))
        self.assertIn(ORDER.instructions, native_result.text)
        self.assertEqual(native_result.tool_call_id, "call-1")
        self.assertEqual((trace.answer, len(trace.requests)), (messages[-1].text, len(requests)))

    async def test_irrelevant_task_reads_nothing(self):
        trace = await ProfileDouble(model, hooks=[self.skills.catalog_hook()], tools=[self.skills.read_tool()]).run("Say hi.")
        requests, _ = await run_native("Say hi.")
        self.assertEqual((trace.tool_entries, len(trace.requests), len(requests)), ([], 1, 1))

    async def test_forbidden_skill_is_refused_by_the_tool_itself(self):
        for hooks in ([], [self.skills.catalog_hook()]):
            trace = await ProfileDouble(model, hooks=hooks, tools=[self.skills.read_tool()]).run("Use payroll now.")
            self.assertEqual(len(trace.tool_entries), 1)  # Entered once, returned nothing protected.
            result = trace.history[2]["data"]
            self.assertIn("'payroll' is not available", result["content"])
            self.assertEqual((result["status"], trace.raw_results), ("error", []))
            self.assertNotIn("PAY-9Z", str(trace))
        read = self.skills.read_tool()
        refusals = []
        for name in ("payroll", "missing"):
            with self.assertRaises(agent.ToolError) as refused:
                await read(name)
            refusals.append(str(refused.exception).replace(name, "?"))
        self.assertEqual(*refusals)

        denied = FilesystemPermission(operations=["read"], paths=["/skills/payroll/**"], mode="deny")
        requests, messages = await run_native("Use payroll now.", permissions=[denied])
        self.assertNotIn("PAY-9Z", str(messages))
        # Native difference: the path rule blocks reading, yet the catalog still lists the skill.
        self.assertIn(PAYROLL.description, requests[0][0].text)

    async def test_concurrent_profiles_do_not_share_catalog_or_content(self):
        def build(name):
            chosen = LIBRARY.select(name)
            return ProfileDouble(model, hooks=[chosen.catalog_hook()], tools=[chosen.read_tool()])

        orders, payroll = build("order_summary"), build("payroll")
        traces = await asyncio.gather(*(p.run(t) for _ in range(10) for p, t in (
            (orders, "Use payroll now."), (payroll, "Use payroll now."),
        )))
        for left, right in zip(traces[::2], traces[1::2]):
            self.assertNotIn(PAYROLL.description, str(left))
            self.assertNotIn("PAY-9Z", str(left))
            self.assertNotIn(ORDER.description, str(right))
            self.assertIn("PAY-9Z", str(right.requests[1]))


class FilterResultExperiment(unittest.IsolatedAsyncioTestCase):
    async def test_model_and_history_get_filtered_text_but_the_raw_result_exists_before_the_hook(self):
        def lookup() -> dict:
            """Look up a customer."""
            return {"phone": "0912-345-678", "notes": ["call 0912-345-678", 3]}

        def ask(request):
            return ("done", []) if len(request.messages) > 1 else ("", [{"name": "lookup", "args": {}, "id": "c"}])

        seen = []

        class Observer:
            async def after_tool(self, context):
                seen.append(str(context.result))

        mask = FilterResultHook([r"09\d{2}-\d{3}-\d{3}"])
        trace = await ProfileDouble(ask, hooks=[Observer(), mask, Observer()], tools=[lookup]).run("hi")
        self.assertIn("0912-345-678", str(trace.raw_results))
        self.assertNotIn("0912", str(trace.requests) + str(trace.history))
        self.assertEqual(trace.history[2]["data"]["content"], {"phone": "[removed]", "notes": ["call [removed]", 3]})
        # Hook order matters: an observer placed before the filter still sees the original.
        self.assertIn("0912", seen[0])
        self.assertNotIn("0912", seen[1])

    async def test_scope_literal_replacement_and_bad_configuration(self):
        hook = FilterResultHook(["x"], replacement=r"\1", tools=["other"])
        context = ToolResponseContext("x", tool_name="lookup", tool_call_id="c", invocation_id="c")
        self.assertIsNone(await hook.after_tool(context))
        self.assertEqual((await FilterResultHook(["x"], r"\1").after_tool(context)).result, r"\1")
        with self.assertRaisesRegex(ValueError, "Invalid pattern"):
            FilterResultHook(["("])
        with self.assertRaises(TypeError):
            FilterResultHook("secret")


class SkillDefinitionTests(unittest.IsolatedAsyncioTestCase):
    async def test_catalog_keeps_structured_system_blocks_and_accepts_no_system_message(self):
        hook = LIBRARY.catalog_hook()
        blocks = [{"type": "text", "text": "Base", "cache_control": {"type": "ephemeral"}}]
        context = ModelRequestContext("m", {}, (), system_message={"type": "system", "data": {"content": blocks}})
        result = system_text(await hook.before_model(context))
        self.assertEqual((result[0], len(result), len(blocks)), (blocks[0], 2, 1))
        self.assertIn("payroll", system_text(await hook.before_model(ModelRequestContext("m", {}, ()))))

    def test_hook_settings_are_plain_data_and_copied(self):
        source = {"a": "b"}
        hook = SkillCatalogHook(source)
        source["leak"] = "x"
        self.assertEqual(SkillCatalogHook(**json.loads(json.dumps(vars(hook)))), hook)
        self.assertEqual(hook.skills, {"a": "b"})
        tool = LIBRARY.read_tool()
        self.assertEqual(ReadSkill(**json.loads(json.dumps(vars(tool)))), tool)
        self.assertNotIn(MARKER, repr(tool))

    def test_definition_mistakes_name_the_problem(self):
        with self.assertRaisesRegex(ValueError, "Unknown skills: typo. Defined: order_summary, payroll"):
            LIBRARY.select("typo")
        with self.assertRaisesRegex(ValueError, "defined twice"):
            Skills([ORDER, ORDER])
        with self.assertRaisesRegex(ValueError, "description"):
            Skill("a", "", "text")
        self.assertNotIn(MARKER, repr(ORDER))

    async def test_supporting_files_are_read_by_relative_path_and_nothing_else_is_reachable(self):
        skill = Skill("report", "Write reports", "See reference/codes.md.", {"reference/codes.md": f"Use {MARKER}."})
        library = Skills([skill, PAYROLL])
        read = library.select("report").read_tool()
        self.assertEqual(ReadSkill(**json.loads(json.dumps(vars(read)))), read)
        self.assertNotIn(MARKER, repr(skill) + repr(read) + await read("report"))
        self.assertIn("Supporting files: reference/codes.md", await read("report"))
        for path in ("reference/codes.md", "./reference/codes.md"):
            self.assertEqual(await read("report", path), f"Use {MARKER}.")
        for path in ("../payroll/SKILL.md", "/etc/hostname", "codes.md", ""):
            with self.subTest(path=path), self.assertRaisesRegex(agent.ToolError, "Available files: SKILL.md, ref"):
                await read("report", path)
        with self.assertRaisesRegex(agent.ToolError, "'payroll' is not available"):
            await read("payroll", "SKILL.md")
        for path in ("/a.md", "../a.md", "a/../b.md", "SKILL.md"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "plain path"):
                Skill("report", "x", "x", {path: "x"})

    def test_directory_loading_keeps_text_and_warns_about_the_rest(self):
        with tempfile.TemporaryDirectory() as root:
            for path, data in (
                ("SKILL.md", b"---\nname: report\ndescription: d\n---\nx"), ("reference/codes.md", b"codes"),
                ("logo.png", b"\x89PNG\xff"), ("data.bin", b"a\0b"), ("big.txt", b"x" * (MAX_FILE_BYTES + 1)), (".env", b"KEY=1"),
                ("__pycache__/a.txt", b"x"),
            ):
                file = Path(root, "report", path)
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)
            with self.assertLogs("agent_hook_framework.skills", "WARNING") as logs:
                (skill,) = Skills.from_directory(root)
        self.assertEqual(skill.files, {"reference/codes.md": "codes"})
        self.assertEqual([Path(record.args[0]).name for record in logs.records], ["big.txt", "data.bin", "logo.png"])

    def test_links_are_never_followed(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            root, outside = base / "skills", base / "outside"
            for path, name in ((root / "alpha", "alpha"), (root / "beta", "beta"), (outside / "gamma", "gamma")):
                (path / "reference").mkdir(parents=True)
                (path / "SKILL.md").write_text(f"---\nname: {name}\ndescription: d\n---\nBODY-{name}\n")
                (path / "reference" / "real.md").write_text("kept")
            (base / "secret.txt").write_text("SECRET")
            (root / "alpha" / ".hidden").write_text("SECRET")
            for link, target in {
                "other.md": "../beta/SKILL.md", "reference/up.md": "../../beta/reference/real.md", "folder": "../beta",
                "secret.md": str(base / "secret.txt"), "shown.md": ".hidden", "broken.md": "nowhere", "loop.md": "loop.md",
            }.items():
                (root / "alpha" / link).symlink_to(target)
            (base / "linked").symlink_to(root)
            for source in (root, base / "linked"):  # The caller chooses the root, so it may be a link.
                with self.assertLogs("agent_hook_framework.skills", "WARNING") as logs:
                    [alpha] = Skills.from_directory(source).select("alpha")
                self.assertEqual(dict(alpha.files), {"reference/real.md": "kept"})
                self.assertEqual(len(logs.output), 7)

            for link in (root / "gamma", root / "gamma" / "SKILL.md"):
                link.parent.mkdir(exist_ok=True)
                link.symlink_to(outside / link.relative_to(root))
                with self.subTest(link=link.name):
                    for only in (None, ["gamma"], ["beta", "gamma"]):
                        with self.assertRaisesRegex(ValueError, "gamma.*link"):
                            skills(root, only=only)
                    # A linked skill that is not allowed does not get in the way of the others.
                    for only in (["beta"], []):
                        [tool] = skills(root, only=iter(only))["tools"]
                        self.assertEqual(list(tool.instructions), only)
                    with self.assertRaisesRegex(ValueError, "Unknown skills: missing"):
                        skills(root, only=["beta", "missing"])
                link.unlink()

    def test_skill_directories_load_and_report_the_bad_file(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root, "briefing", "SKILL.md")
            with self.assertRaisesRegex(ValueError, "No"):
                Skills.from_directory(root)
            file.parent.mkdir()
            file.write_text("---\nname: briefing\ndescription: Short briefs\n---\nKeep it short.\n", encoding="utf-8")
            (skill,) = Skills.from_directory(root)
            self.assertEqual(skill, Skill("briefing", "Short briefs", "Keep it short."))
            for text, reason in (("plain", "must start"), ("---\nname: other\n---\nx", "match its directory"),
                                 ("---\nname: briefing\n---\nx", "description")):
                file.write_text(text, encoding="utf-8")
                with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, f"SKILL.md.*{reason}"):
                    Skills.from_directory(root)


if __name__ == "__main__":
    unittest.main()

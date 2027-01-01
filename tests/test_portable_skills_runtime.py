"""Issue #28: one skills folder and allow list on ``agent.profile()`` (real services) and on LangChain."""

import asyncio
import os
import subprocess
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

if not {"TEMPORAL_ADDRESS", "AGENT_HOOK_STORE"} <= set(os.environ):
    raise unittest.SkipTest("Set TEMPORAL_ADDRESS and AGENT_HOOK_STORE for runtime tests; see dev.env")

import portable_hooks_app as app
import runtime_app
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from portable_hooks import NotSupported, needs
from portable_hooks.adapters import agent_profile as ours
from portable_hooks.adapters import langchain as native
from test_portability_runtime import PortabilityRuntimeCase
from test_portable_hooks_runtime import visible

from agent_hook_framework import agent
from agent_hook_framework.capabilities import combine
from agent_hook_framework.skills import ReadSkill

SYSTEM = "Answer briefly."
ALPHA, BETA, FILE = "BODY-ALPHA-71", "BODY-BETA-82", "FILE-ALPHA-93"
READ_ALPHA, READ_BETA, READ_MISSING = ({"name": name} for name in ("alpha", "beta", "missing"))


class PortableSkills(PortabilityRuntimeCase):
    apps = ["portable_hooks_app", "agent_hook_framework.skills"]

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.reads = []  # Every time the tool really runs, on either side.
        original = ReadSkill.read

        def read(tool, *args):
            self.reads.append(args)
            return original(tool, *args)

        self.enterContext(patch.object(ReadSkill, "read", read))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for name, body in (("alpha", f"{ALPHA}. See reference/codes.md."), ("beta", BETA)):
            (self.folder / name).mkdir()
            (self.folder / name / "SKILL.md").write_text(f"---\nname: {name}\ndescription: About {name}\n---\n{body}\n")
        (self.folder / "alpha" / "reference").mkdir()
        (self.folder / "alpha" / "reference" / "codes.md").write_text(FILE)

    def new_task(self, *reads):
        """Request one read per turn, whether or not the tool is offered, then answer."""
        key = uuid4().hex
        runtime_app.SCRIPTS[key] = lambda results: (
            AIMessage("", tool_calls=[runtime_app.call("read_skill", f"c{len(results)}", **reads[len(results)])])
            if len(results) < len(reads) else AIMessage("done")
        )
        self.addCleanup(runtime_app.SCRIPTS.pop, key)
        return f"{key}: hello"

    def take(self, task):
        """The messages of each request, the tools offered with it as (name, description, arguments), and the reads."""
        requests = runtime_app.REQUESTS.pop(task.split(":")[0])
        offered = []
        for _, options in requests:
            schemas = [tool if isinstance(tool, dict) else convert_to_openai_tool(tool) for tool in options.get("tools", ())]
            functions = [schema["function"] for schema in schemas]
            offered.append(sorted((
                item["name"], item["description"],
                tuple(sorted((key, value["type"], value.get("default")) for key, value in item["parameters"]["properties"].items())),
                tuple(item["parameters"].get("required", ())),
            ) for item in functions))
        reads = list(self.reads)
        self.reads.clear()
        return [visible(messages) for messages, _ in requests], offered, reads

    async def on_profile(self, task, only=None, *, mounted=True, system=SYSTEM, alone=False):
        """``alone`` puts the catalog in the tool, so that nothing but the tool is mounted."""
        if alone:
            capabilities = [{"tools": [ours.skills_tool(self.folder, only=only)]}]
        else:
            capabilities = [ours.skills(self.folder, only=only)] if mounted else []
        await agent.profile(system_prompt=system, **combine(*capabilities, tools=[app.find_contact])).run(task)
        return self.take(task)

    async def on_langchain(self, task, only=None, *, mounted=True, system=SYSTEM, sync=False, alone=False):
        tools = [native.skills_tool(self.folder, only=only)] if alone else []
        assistant = create_agent(
            runtime_app.ScriptModel(), tools=[StructuredTool.from_function(app.find_contact), *tools], system_prompt=system,
            middleware=[native.SkillsMiddleware(self.folder, only=only)] if mounted and not alone else [],
        )
        await (partial(asyncio.to_thread, assistant.invoke) if sync else assistant.ainvoke)({"messages": [HumanMessage(task)]})
        return self.take(task)

    async def on_both(self, *reads, **options):
        """Run the same task everywhere, require the same result, and return it."""
        task = self.new_task(*reads)
        result = await self.on_profile(task, **options)
        for sync in (False, True):
            self.assertEqual(result, await self.on_langchain(task, sync=sync, **options))
        return result

    async def test_the_first_request_holds_only_names_and_descriptions(self):
        [request], [tools], reads = await self.on_both()
        self.assertEqual(reads, [])
        self.assertEqual(request[0][1], (
            f"{SYSTEM}\n\nAvailable skills:\n- alpha: About alpha\n- beta: About beta\n"
            "When a task matches a skill, call `read_skill` with its name before you start."
        ))
        self.assertEqual([tool[0] for tool in tools], ["find_contact", "read_skill"])
        for text in (ALPHA, BETA, FILE):
            self.assertNotIn(text, str((request, tools)))

    async def test_reading_one_skill_shows_only_that_skill(self):
        (_, second), _, reads = await self.on_both(READ_ALPHA)
        self.assertEqual((reads, ALPHA in str(second)), ([("alpha", "SKILL.md")], True))
        (first, second, third), _, reads = await self.on_both(READ_ALPHA, {"name": "alpha", "file": "reference/codes.md"})
        self.assertEqual(reads, [("alpha", "SKILL.md"), ("alpha", "reference/codes.md")])
        self.assertNotIn(ALPHA, str(first))
        self.assertIn(ALPHA, second[-1][1])
        self.assertNotIn(FILE, str(second))
        self.assertEqual(third[-1][1:], (FILE, [], "c1", "success"))
        self.assertNotIn(BETA, str((first, second, third)))
        # Added to each request once, and never to the conversation.
        self.assertEqual([str(request).count("About alpha") for request in (first, second, third)], [1, 1, 1])

    async def test_a_skill_that_is_not_allowed_looks_like_one_that_does_not_exist(self):
        refusals = []
        for read in (READ_BETA, READ_MISSING):
            (first, second), tools, _ = await self.on_both(read, only=["alpha"])
            self.assertNotIn("beta", str((first, tools)))
            self.assertNotIn(BETA, str(second))
            self.assertEqual(second[-1][4], "error")
            refusals.append(second[-1][1].replace(read["name"], "?"))
        self.assertEqual(*refusals)
        self.assertIn("Available skills: alpha.", refusals[0])

    async def test_agents_with_different_skills_run_side_by_side(self):
        for run in (self.on_profile, self.on_langchain):
            tasks = [(self.new_task(READ_BETA), name) for _ in range(3) for name in ("alpha", "beta")]
            for (_, name), (requests, *_) in zip(tasks, await asyncio.gather(*(run(task, [name]) for task, name in tasks))):
                other = "alpha" if name == "beta" else "beta"
                self.assertIn(f"About {name}", str(requests))
                self.assertNotIn(f"About {other}", str(requests))
                self.assertEqual(BETA in str(requests), name == "beta")

    async def test_a_tool_alone_shows_the_catalog_and_reads_on_demand(self):
        (first, second, third), tools, reads = await self.on_both(
            READ_ALPHA, {"name": "alpha", "file": "reference/codes.md"}, alone=True)
        [plain], [with_hook], _ = await self.on_both()
        [ours_alone], [usual] = ([item for item in offered if item[0] == "read_skill"] for offered in (tools[0], with_hook))
        self.assertEqual(ours_alone[1], f"{usual[1]}\n\nAvailable skills:\n- alpha: About alpha\n- beta: About beta")
        self.assertEqual(ours_alone[2:], usual[2:])
        self.assertEqual(tools[0], tools[2])
        self.assertEqual(first[0][1], SYSTEM)
        for text in (ALPHA, BETA, FILE):
            self.assertNotIn(text, str((first, tools)))
        self.assertEqual((ALPHA in second[-1][1], FILE in str(second)), (True, False))
        self.assertEqual(third[-1][1:], (FILE, [], "c1", "success"))
        self.assertEqual(reads, [("alpha", "SKILL.md"), ("alpha", "reference/codes.md")])

    async def test_a_tool_alone_keeps_to_the_allowed_skills(self):
        for read in (READ_BETA, READ_MISSING, {"name": "alpha", "file": "../beta/SKILL.md"}):
            (_, second), tools, _ = await self.on_both(read, only=["alpha"], alone=True)
            self.assertNotIn("beta", str(tools))
            self.assertEqual((second[-1][4], BETA in str(second)), ("error", False))
        (_, second), tools, _ = await self.on_both(READ_ALPHA, only=[], alone=True)
        self.assertNotIn("Available skills", str(tools))
        self.assertEqual((second[-1][4], ALPHA in str(second)), ("error", False))
        for run in (self.on_profile, self.on_langchain):
            tasks = [(self.new_task(READ_BETA), name) for name in ("alpha", "beta") * 2]
            for (_, name), (requests, tools, _) in zip(
                tasks, await asyncio.gather(*(run(task, [name], alone=True) for task, name in tasks)),
            ):
                self.assertEqual(("About alpha" in str(tools), "About beta" in str(tools)), (name == "alpha", name == "beta"))
                self.assertEqual(BETA in str(requests), name == "beta")

    async def test_a_tool_alone_does_not_share_its_schema(self):
        ours.skills_tool(self.folder).parameters["properties"]["file"]["default"] = "reference/codes.md"
        (_, second), _, _ = await self.on_both(READ_ALPHA, alone=True)
        self.assertEqual((ALPHA in str(second), FILE in str(second)), (True, False))

    async def test_a_tool_alone_refuses_malformed_calls(self):
        for arguments in ({}, {"name": 3}, {"name": "alpha", "file": None}):
            with self.subTest(arguments=arguments):
                for run in (self.on_profile, self.on_langchain):
                    (_, second), _, reads = await run(self.new_task(arguments), alone=True)
                    self.assertEqual((second[-1][4], reads), ("error", []))
        (_, second), _, reads = await self.on_profile(self.new_task({"name": "alpha", "extra": 1}), alone=True)
        self.assertEqual((second[-1][1], reads), ("Error: read_skill does not accept extra.", []))

    async def test_a_tool_alone_needs_only_to_be_registered(self):
        for module in (ours, native):
            self.addCleanup(setattr, module, "OFFERED", module.OFFERED)
            module.OFFERED = needs.ALL - {needs.REGISTER_TOOL}
            with self.assertRaisesRegex(NotSupported, needs.REGISTER_TOOL):
                module.skills_tool(self.folder)
            module.OFFERED = {needs.REGISTER_TOOL}
        (_, second), _, _ = await self.on_both(READ_ALPHA, alone=True)
        self.assertIn(ALPHA, str(second))

    async def test_malformed_calls_reveal_nothing_but_are_handled_by_each_framework(self):
        """A difference between the frameworks: LangChain ignores an argument that the tool does not have."""
        for arguments, on_langchain in (({}, "error"), ({"name": 3}, "error"), ({"name": "alpha", "extra": 1}, "success")):
            for run, status in ((self.on_profile, "error"), (self.on_langchain, on_langchain)):
                with self.subTest(arguments=arguments, run=run.__name__):
                    (_, second), _, reads = await run(self.new_task(arguments))
                    self.assertEqual((second[-1][4], ALPHA in str(second), len(reads)), (status, *[status == "success"] * 2))

    async def test_without_the_capability_nothing_of_it_is_left(self):
        task = f"{uuid4().hex}: hello"
        self.addCleanup(runtime_app.SCRIPTS.pop, task.split(":")[0])
        runtime_app.SCRIPTS[task.split(":")[0]] = lambda results: (
            AIMessage("done") if results else AIMessage("", tool_calls=[runtime_app.call("find_contact", name="bob")])
        )
        on_profile = await self.on_profile(task, mounted=False)
        (first, second), tools, _ = on_profile
        self.assertEqual(on_profile, await self.on_langchain(task, mounted=False))
        self.assertEqual((first[0][1], [[tool[0] for tool in item] for item in tools]), (SYSTEM, [["find_contact"]] * 2))
        self.assertIn("bob@example.com", second[-1][1])

    async def test_paths_outside_the_skill_are_refused(self):
        for file in ("../beta/SKILL.md", "/etc/hostname", "reference/missing.md"):
            (_, second), _, _ = await self.on_both({"name": "alpha", "file": file})
            self.assertEqual(second[-1][4], "error")
            self.assertNotIn(BETA, str(second))

    async def test_each_missing_permission_stops_the_whole_capability(self):
        builds = {ours: lambda: ours.skills(self.folder), native: lambda: native.SkillsMiddleware(self.folder)}
        for module, build in builds.items():
            self.addCleanup(setattr, module, "OFFERED", module.OFFERED)
            for missing in (needs.MODIFY_PROMPT, needs.READ_TOOLS, needs.REGISTER_TOOL):
                with self.subTest(module=module.__name__, missing=missing):
                    module.OFFERED = needs.ALL - {missing}
                    with self.assertRaisesRegex(NotSupported, missing):
                        build()
            module.OFFERED = needs.SKILLS  # Nothing else is needed to complete a task.
        (_, second), _, reads = await self.on_both(READ_ALPHA)
        self.assertEqual((ALPHA in str(second), len(reads)), (True, 1))

    async def test_links_do_not_bring_in_another_skill(self):
        (self.folder / "alpha" / "notes.md").symlink_to("../beta/SKILL.md")
        with self.assertLogs("agent_hook_framework.skills", "WARNING"):
            (_, second, third), _, _ = await self.on_both(READ_ALPHA, {"name": "alpha", "file": "notes.md"}, only=["alpha"])
        self.assertNotIn("notes.md", str(second))
        self.assertEqual(third[-1][4], "error")
        self.assertNotIn(BETA, str(third))

    async def test_a_linked_skill_stops_only_the_agents_that_may_use_it(self):
        (self.folder / "shared").symlink_to("beta")
        (self.folder / "file").mkdir()
        (self.folder / "file" / "SKILL.md").symlink_to("../beta/SKILL.md")
        (_, second), _, _ = await self.on_both(READ_ALPHA, only=["alpha"])
        self.assertIn(ALPHA, second[-1][1])
        for name in ("shared", "file"):
            (_, second), _, _ = await self.on_both({"name": name}, only=["alpha"])
            self.assertEqual((second[-1][4], BETA in str(second)), ("error", False))
            for build in (ours.skills, native.SkillsMiddleware):
                with self.assertRaisesRegex(ValueError, "link"):
                    build(self.folder, only=[name])
        await self.on_both(READ_ALPHA, only=[])

    async def test_redaction_also_covers_what_a_skill_returns(self):
        (self.folder / "beta" / "SKILL.md").write_text(f"---\nname: beta\ndescription: d\n---\n{BETA} bob@example.com")
        task = self.new_task(READ_BETA)
        result = await agent.profile(**combine(ours.skills(self.folder), hooks=[ours.RedactHook()])).run(task)
        (_, on_profile), *_ = self.take(task)
        saved = [[item["data"]["content"] for item in result.messages if item["type"] == "tool"]]
        for middleware in ([native.SkillsMiddleware(self.folder), native.RedactMiddleware()],
                           [native.RedactMiddleware(), native.SkillsMiddleware(self.folder)]):
            state = await create_agent(runtime_app.ScriptModel(), middleware=middleware).ainvoke({"messages": [HumanMessage(task)]})
            (_, on_langchain), *_ = self.take(task)
            self.assertEqual(on_langchain, on_profile)
            saved.append([message.text for message in state["messages"] if message.type == "tool"])
        self.assertEqual(saved, [[f"{BETA} [REDACTED_EMAIL]"]] * 3)

    async def test_a_catalog_already_in_the_prompt_is_repeated_only_by_the_profile(self):
        [request], *_ = await self.on_both()
        catalog = request[0][1].removeprefix(f"{SYSTEM}\n\n")
        for run, count in ((self.on_profile, 2), (self.on_langchain, 1)):
            [request], *_ = await run(self.new_task(), system=catalog)
            self.assertEqual(request[0][1].count("Available skills:"), count)

    def test_programs_without_skills_may_have_their_own_read_skill(self):
        program = """
from agent_hook_framework import agent

@agent.tool("read_skill")
def mine(name: str) -> str:
    'An existing tool.'
    return name

from portable_hooks.adapters.agent_profile import RedactHook, skills
agent.profile(tools=["read_skill"], hooks=[RedactHook()])
try:
    skills("unused")
except agent.ProfileError as exc:
    print(exc)
"""
        paths = os.pathsep.join(path for path in sys.path if path)
        done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": paths})
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "Tool 'read_skill' is already registered"), done.stderr)

    async def test_settings_are_checked_the_same_way(self):
        for build in (ours.skills, native.SkillsMiddleware):
            for only, error in ((["gamma"], ValueError), ("alpha", TypeError)):
                with self.assertRaises(error):
                    build(self.folder, only=only)

    async def test_no_allowed_skills_leaves_the_prompt_alone(self):
        (first, second), _, _ = await self.on_both(READ_ALPHA, only=[])
        self.assertEqual(first[0][1], SYSTEM)
        self.assertNotIn(ALPHA, str(second))

    async def test_another_tool_with_the_same_name_is_an_error(self):
        def read_skill(name: str) -> str:
            """Something else."""
            return "other"

        own = StructuredTool.from_function(read_skill)
        assistant = create_agent(
            runtime_app.ScriptModel(), tools=[own], middleware=[native.SkillsMiddleware(self.folder)],
        )
        with self.assertRaisesRegex(ValueError, "read_skill"):
            await assistant.ainvoke({"messages": [HumanMessage(self.new_task())]})


if __name__ == "__main__":
    unittest.main()

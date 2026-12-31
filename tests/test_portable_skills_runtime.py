"""Issue #28: one skills folder and allow list on ``agent.profile()`` (real services) and on LangChain."""

import asyncio
import os
import tempfile
import unittest
from functools import partial
from pathlib import Path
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

SYSTEM = "Answer briefly."
ALPHA, BETA, FILE = "BODY-ALPHA-71", "BODY-BETA-82", "FILE-ALPHA-93"
READ_ALPHA, READ_BETA, READ_MISSING = ({"name": name} for name in ("alpha", "beta", "missing"))


class PortableSkills(PortabilityRuntimeCase):
    apps = ["portable_hooks_app"]

    async def asyncSetUp(self):
        await super().asyncSetUp()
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

    @staticmethod
    def take(task):
        """The messages of each request, and the tools offered with it as (name, description, arguments)."""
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
        return [visible(messages) for messages, _ in requests], offered

    async def on_profile(self, task, only=None, *, mounted=True):
        capabilities = [ours.skills(self.folder, only=only)] if mounted else []
        await agent.profile(system_prompt=SYSTEM, **combine(*capabilities, tools=[app.find_contact])).run(task)
        return self.take(task)

    async def on_langchain(self, task, only=None, *, mounted=True, sync=False):
        assistant = create_agent(
            runtime_app.ScriptModel(), tools=[StructuredTool.from_function(app.find_contact)], system_prompt=SYSTEM,
            middleware=[native.SkillsMiddleware(self.folder, only=only)] if mounted else [],
        )
        await (partial(asyncio.to_thread, assistant.invoke) if sync else assistant.ainvoke)({"messages": [HumanMessage(task)]})
        return self.take(task)

    async def on_both(self, *reads, **options):
        """Run the same task everywhere, require the same result, and return it."""
        task = self.new_task(*reads)
        requests, tools = await self.on_profile(task, **options)
        for sync in (False, True):
            self.assertEqual((requests, tools), await self.on_langchain(task, sync=sync, **options))
        return requests, tools

    async def test_the_first_request_holds_only_names_and_descriptions(self):
        [request], [tools] = await self.on_both()
        self.assertEqual(request[0][1], (
            f"{SYSTEM}\n\nAvailable skills:\n- alpha: About alpha\n- beta: About beta\n"
            "When a task matches a skill, call `read_skill` with its name before you start."
        ))
        self.assertEqual([tool[0] for tool in tools], ["find_contact", "read_skill"])
        for text in (ALPHA, BETA, FILE):
            self.assertNotIn(text, str((request, tools)))

    async def test_reading_one_skill_shows_only_that_skill(self):
        (first, second, third), _ = await self.on_both(READ_ALPHA, {"name": "alpha", "file": "reference/codes.md"})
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
            (first, second), tools = await self.on_both(read, only=["alpha"])
            self.assertNotIn("beta", str((first, tools)))
            self.assertNotIn(BETA, str(second))
            self.assertEqual(second[-1][4], "error")
            refusals.append(second[-1][1].replace(read["name"], "?"))
        self.assertEqual(*refusals)
        self.assertIn("Available skills: alpha.", refusals[0])

    async def test_agents_with_different_skills_run_side_by_side(self):
        for run in (self.on_profile, self.on_langchain):
            tasks = [(self.new_task(READ_BETA), name) for _ in range(3) for name in ("alpha", "beta")]
            for (_, name), (requests, _) in zip(tasks, await asyncio.gather(*(run(task, [name]) for task, name in tasks))):
                other = "alpha" if name == "beta" else "beta"
                self.assertIn(f"About {name}", str(requests))
                self.assertNotIn(f"About {other}", str(requests))
                self.assertEqual(BETA in str(requests), name == "beta")

    async def test_malformed_calls_reveal_nothing_but_are_handled_by_each_framework(self):
        """A difference between the frameworks: LangChain ignores an argument that the tool does not have."""
        for arguments, on_langchain in (({}, "error"), ({"name": 3}, "error"), ({"name": "alpha", "extra": 1}, "success")):
            for run, status in ((self.on_profile, "error"), (self.on_langchain, on_langchain)):
                with self.subTest(arguments=arguments, run=run.__name__):
                    (_, second), _ = await run(self.new_task(arguments))
                    self.assertEqual((second[-1][4], ALPHA in str(second)), (status, status == "success"))

    async def test_without_the_capability_nothing_of_it_is_left(self):
        task = f"{uuid4().hex}: hello"
        self.addCleanup(runtime_app.SCRIPTS.pop, task.split(":")[0])
        runtime_app.SCRIPTS[task.split(":")[0]] = lambda results: (
            AIMessage("done") if results else AIMessage("", tool_calls=[runtime_app.call("find_contact", name="bob")])
        )
        on_profile = await self.on_profile(task, mounted=False)
        (first, second), tools = on_profile
        self.assertEqual(on_profile, await self.on_langchain(task, mounted=False))
        self.assertEqual((first[0][1], [[tool[0] for tool in item] for item in tools]), (SYSTEM, [["find_contact"]] * 2))
        self.assertIn("bob@example.com", second[-1][1])

    async def test_paths_outside_the_skill_are_refused(self):
        for file in ("../beta/SKILL.md", "/etc/hostname", "reference/missing.md"):
            (_, second), _ = await self.on_both({"name": "alpha", "file": file})
            self.assertEqual(second[-1][4], "error")
            self.assertNotIn(BETA, str(second))

    async def test_each_missing_permission_stops_the_whole_capability(self):
        builds = {ours: lambda: ours.skills(self.folder), native: lambda: native.SkillsMiddleware(self.folder)}
        for module, build in builds.items():
            self.addCleanup(setattr, module, "OFFERED", module.OFFERED)
            for missing in (needs.MODIFY_PROMPT, needs.REGISTER_TOOL):
                with self.subTest(module=module.__name__, missing=missing):
                    module.OFFERED = needs.ALL - {missing}
                    with self.assertRaisesRegex(NotSupported, missing):
                        build()
            module.OFFERED = needs.SKILLS  # Nothing else is needed.
            build()

    async def test_settings_are_checked_the_same_way(self):
        for build in (ours.skills, native.SkillsMiddleware):
            for only, error in ((["gamma"], ValueError), ("alpha", TypeError)):
                with self.assertRaises(error):
                    build(self.folder, only=only)

    async def test_no_allowed_skills_leaves_the_prompt_alone(self):
        (first, second), _ = await self.on_both(READ_ALPHA, only=[])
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

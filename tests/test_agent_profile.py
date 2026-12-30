import subprocess
import sys
import unittest
from dataclasses import dataclass
from unittest.mock import patch

from agent_hook_framework import agent
from agent_hook_framework.runtime import registry

try:
    import runtime_app as app
    from agent_hook_framework.runtime.catalog import _load_tool
except ModuleNotFoundError as exc:
    if exc.name != "langchain_core":
        raise
    raise unittest.SkipTest("Install the runtime extra for profile tests") from exc


@dataclass(frozen=True)
class Undecorated(app.Mask):
    pass


@agent.hook("test.settings")
@dataclass(frozen=True)
class Settings:
    value: object

    async def before_model(self, context):
        return None


class ProfileTests(unittest.TestCase):
    def test_profile_works_without_arguments_and_does_not_run_hooks(self):
        app.EVENTS.clear()
        self.assertEqual(agent.profile().spec["max_turns"], 8)
        spec = agent.profile(
            name="a", hooks=[app.Mask("phone"), app.Trace()],
            tools=[app.lookup, "installed_elsewhere", app.ReadDocument(["brief"])],
        ).spec
        self.assertEqual(spec["hooks"][0], {"name": "test.mask", "version": 1, "config": {"field": "phone"}})
        self.assertEqual(spec["tools"], [
            {"name": "lookup", "config": {}}, {"name": "installed_elsewhere", "config": {}},
            {"name": "read_document", "config": {"allowed": ["brief"]}},
        ])
        self.assertEqual(app.EVENTS, [])

    def test_definition_is_fixed_when_the_profile_is_created(self):
        allowed = ["brief"]
        assistant = agent.profile(tools=[app.ReadDocument(allowed)])
        allowed.append("private")
        self.assertEqual(assistant.spec["tools"][0]["config"], {"allowed": ["brief"]})

    def test_invalid_arguments_name_their_position(self):
        cases = [
            ({"hooks": [app.Trace(), object()]}, r"hooks\[1\] object is not registered"),
            ({"hooks": [app.Mask]}, r"hooks\[0\] is a class; pass an instance such as Mask\(\)"),
            ({"hooks": [Undecorated()]}, r"hooks\[0\] Undecorated is not registered"),
            ({"hooks": [Settings(print)]}, r"hooks\[0\] Settings\.value is builtin_function_or_method"),
            ({"hooks": [Settings((1,))]}, r"\.value is tuple"),
            ({"hooks": [Settings({"a": [float("nan")]})]}, r"\.value\['a'\]\[0\] must be a finite number"),
            ({"hooks": app.Mask()}, "hooks must be a list"),
            ({"tools": "lookup"}, "tools must be a list"),
            ({"tools": [lambda: 1]}, r"tools\[0\] .* is not registered"),
            ({"tools": [app.ReadDocument]}, r"tools\[0\] is a class"),
            ({"tools": ["read_document"]}, r"takes settings; pass ReadDocument"),
            ({"tools": [app.lookup, "lookup"]}, r"tools\[1\] repeats"),
            ({"skills": ["brief", 3]}, r"skills\[1\]"),
            ({"max_turns": 0}, "max_turns"),
            ({"max_turns": True}, "max_turns"),
            ({"model_settings": {"temprature": 1}}, "does not support temprature"),
        ]
        for arguments, message in cases:
            with self.subTest(arguments=arguments), self.assertRaisesRegex(agent.ProfileError, message):
                agent.profile(**arguments)

    def test_invalid_capabilities_are_rejected_at_definition(self):
        with patch.dict(registry.HOOKS), patch.dict(registry.TOOLS):
            @dataclass(frozen=True)
            class Typo:
                async def after_tools(self, context): ...

            @dataclass(frozen=True)
            class Blocking:
                def after_tool(self, context): ...

            @dataclass
            class Mutable:
                async def after_tool(self, context): ...

            for cls, message in ((Typo, "implements none"), (Blocking, "must be an async"), (Mutable, "frozen")):
                with self.subTest(cls=cls), self.assertRaisesRegex(agent.ProfileError, message):
                    agent.hook("invalid")(cls)
            with self.assertRaisesRegex(agent.ProfileError, "already registered"):
                @agent.hook("test.mask")
                @dataclass(frozen=True)
                class Other:
                    async def after_tool(self, context): ...
            with self.assertRaisesRegex(agent.ProfileError, "docstring"):
                @agent.tool("silent")
                def silent(): ...

            def make_tool():
                @agent.tool("closure")
                def closure():
                    """Look something up."""

            with self.assertRaisesRegex(agent.ProfileError, "top level of a module"):
                make_tool()

    def test_misdeclared_tool_contexts_are_rejected_at_definition(self):
        def twice(a: agent.ToolContext, b: agent.ToolContext): ...
        def optional(run: agent.ToolContext | None): ...
        def positional(run: agent.ToolContext, /): ...
        def unresolved(run: "missing.ToolContext"): ...

        for target, message in (
            (twice, "Tool 'invalid' declares agent.ToolContext twice, as a and b"),
            (optional, "annotate run as exactly agent.ToolContext"),
            (positional, "run must be a normal parameter"),
            (unresolved, "cannot resolve the type of run"),
        ):
            target.__qualname__ = target.__name__  # Pretend it is at the top level of the module.
            with self.subTest(target=target), self.assertRaisesRegex(agent.ProfileError, message):
                agent.tool("invalid", description="x")(target)
        self.assertNotIn("invalid", registry.TOOLS)

    def test_a_tool_context_leaves_the_rest_of_the_schema_unchanged(self):
        def plain(ref: str, limit: int = 3) -> str: ...
        def with_context(ref: str, run: agent.ToolContext, limit: int = 3) -> str: ...
        def postponed(ref: "str", run: "agent.ToolContext", limit: "int" = 3) -> "str": ...

        schemas = [
            _load_tool(registry.ToolDefinition("t", call, "x", False, registry._context_parameter("t", call))).schema
            for call in (plain, with_context, postponed)
        ]
        self.assertEqual(schemas[0], schemas[1])
        self.assertEqual(schemas[0], schemas[2])

    def test_hook_in_the_running_script_is_rejected(self):
        code = (
            "from dataclasses import dataclass\nfrom agent_hook_framework import agent\n"
            "@agent.hook('x')\n@dataclass(frozen=True)\nclass X:\n    async def after_tool(self, c): ...\n"
            "agent.profile(hooks=[X()])"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertIn("importable module, not in the script being run", result.stderr)

    def test_defining_profiles_needs_no_optional_dependency(self):
        code = (
            "import sys\nfrom agent_hook_framework import agent\nagent.profile(tools=['x'])\n"
            "assert not {'temporalio', 'asyncpg', 'langchain_core'} & set(sys.modules)"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


class ConfigTests(unittest.TestCase):
    def test_missing_and_malformed_settings_are_named(self):
        try:
            from agent_hook_framework.runtime.config import RuntimeConfig
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        good = {
            "TEMPORAL_ADDRESS": "h:7233", "AGENT_HOOK_QUEUE": "q", "AGENT_HOOK_STORE": "postgresql://u:hidden@h/d",
        }
        config = RuntimeConfig.from_env(good)
        self.assertEqual((config.connection["target_host"], config.start_timeout), ("h:7233", 10.0))
        self.assertNotIn("hidden", repr(config))
        for changes, message in (
            ({"TEMPORAL_ADDRESS": "", "AGENT_HOOK_STORE": ""}, "missing TEMPORAL_ADDRESS, AGENT_HOOK_STORE"),
            ({"AGENT_HOOK_STORE": "sqlite:///x"}, "postgresql://"),
            ({"AGENT_HOOK_START_TIMEOUT": "soon"}, "positive number"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(agent.RuntimeNotConfigured, message):
                RuntimeConfig.from_env({**good, **changes})


if __name__ == "__main__":
    unittest.main()

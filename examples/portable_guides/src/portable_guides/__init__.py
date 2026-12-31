"""Read a guide that the agent's policy allows: one task, written natively twice and packaged in several ways.

``native_pydantic`` and ``native_graph`` are what the author already had. The other modules package them:

    from portable_guides.from_core import guides              # Extracted rules, no source framework needed
    from portable_guides.from_pydantic import guides          # The unchanged Pydantic AI toolset
    from portable_guides.from_graph import guides             # The unchanged LangGraph graph
"""

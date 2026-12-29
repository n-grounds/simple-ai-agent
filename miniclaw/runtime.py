"""Factory helpers shared by the CLI and other frontends."""

from __future__ import annotations

import dataclasses
from typing import Any

from .agent import Agent
from .config import Config
from .executor import Approver, CommandExecutor
from .llm import LLMClient, make_client
from .mcp import open_session


def build_agent(
    config: Config,
    *,
    llm: LLMClient | Any | None = None,
    approver: Approver | None = None,
    approval: str | None = None,
    extra_instructions: str = "",
) -> Agent:
    """Create an Agent for one frontend request.

    ``approval`` overrides ``agent.approval`` for this agent only. ``llm`` lets
    a frontend reuse one client across requests so capability detection is
    cached.
    """
    settings = config.agent if approval is None else dataclasses.replace(config.agent, approval=approval)
    client = llm if llm is not None else make_client(config.llm)
    executor = CommandExecutor(
        workspace=settings.workspace,
        timeout=settings.command_timeout,
        output_limit=settings.max_output_chars,
        approval=settings.approval,
        approver=approver,
        extra_env=settings.env,
    )
    extra = "\n\n".join(
        part.strip()
        for part in (settings.extra_instructions, extra_instructions)
        if part and part.strip()
    )
    mcp_factory = None
    if config.mcp.servers:
        servers = config.mcp.servers

        def mcp_factory(task: str):
            return open_session(
                servers,
                task,
                workspace=settings.workspace,
                output_limit=settings.max_output_chars,
            )

    return Agent(
        llm=client,
        executor=executor,
        settings=settings,
        extra_instructions=extra,
        mcp_factory=mcp_factory,
    )

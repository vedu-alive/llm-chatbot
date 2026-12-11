"""Run from chat/:  python -m pytest test_tools.py -v -s   (or: python test_tools.py)"""
import asyncio
from langchain_core.messages import HumanMessage
from chatbot_backend import chatbot, agentTools, calculate, run_async


def test_calculate_tool():
    out = calculate.invoke({"num1": 6, "num2": 3, "operator": "div"})
    assert out["result"] == 2


def test_mcp_tools_loaded():
    names = [t.name for t in agentTools]
    print("Loaded tools:", names)
    # Local tools are always present; Figma tools only if the MCP server is reachable/authorized.
    assert "calculate" in names
    assert len(names) > 2, "No MCP (Figma) tools loaded - server unreachable or needs auth"


def test_agent_calls_tool_end_to_end():
    async def go():
        cfg = {"configurable": {"thread_id": "test-thread-1"}}
        res = await chatbot.ainvoke(
            {"messages": [HumanMessage(content="Use the calculator to multiply 12 by 7")]},
            config=cfg,
        )
        return res["messages"]

    msgs = run_async(go())
    assert any(getattr(m, "type", "") == "tool" for m in msgs), "Model did not call a tool"
    assert "84" in msgs[-1].text


if __name__ == "__main__":
    test_calculate_tool()
    test_mcp_tools_loaded()
    test_agent_calls_tool_end_to_end()
    print("all passed")

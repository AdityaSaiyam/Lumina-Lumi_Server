# Plan for Tool Execution Logging

## Goal
Improve the terminal logging in the Lumina Lumi Server to clearly and professionally display tool execution details, specifically:
- What tool gets called
- What arguments were passed
- What was the output/result
- Clear, prominent display of any errors that occur

## Current State Analysis
- The server currently uses standard `logging` (`log = logging.getLogger("pipeline")`).
- Tools are executed via `ToolRouter.route_tool` in `BRAIN/tools_router.py`.
- Server tools are defined in `BRAIN/tools.py` (`execute_tool` function).
- Client tools are routed via `ToolRouter._route_client_tool`.
- There is currently minimal or no logging in `tools_router.py` and `tools.py` regarding the *actual execution* of these tools, their inputs, or outputs.

## Proposed Strategy

1. **Integration Point:** `BRAIN/tools_router.py`
   - This is the central choke point for both server and client tools.
   - We will add logging right before a tool is dispatched, and right after it completes (or fails).

2. **Logging Format:**
   - We will utilize the standard `logging` library but we can use `rich` for formatting if we want to add color and tables, or format it cleanly using standard ASCII art/structure so it stands out in the standard terminal. Given the prompt asks for "professional and better logging... always show errors", a structured, clearly separated log block is ideal.
   - *Alternative:* Use `rich` for terminal output. Since `rich` is already used in the client, if it's available in the server environment, we can use `rich.console.Console` for highly visual tool execution blocks. If we stick to `logging`, we can build visually distinct multiline logs.

3. **Log Content:**
   - **On Call:**
     - Log `[TOOL CALL]`
     - Tool Name
     - Route (Server/Client)
     - Arguments (JSON formatted, possibly truncated if too large)
   - **On Success:**
     - Log `[TOOL SUCCESS]`
     - Tool Name
     - Result summary (truncated to avoid flooding the terminal, but showing enough context)
   - **On Error:**
     - Log `[TOOL ERROR]` (in Red/Warning level)
     - Tool Name
     - Full error message/stack trace.

## Next Steps
1. Update `BRAIN/tools_router.py` to import `logging` (and optionally `rich`).
2. Add a wrapper in `route_tool` to log the initiation.
3. Capture the result from both server execution (`execute_tool`) and client execution (`_route_client_tool`).
4. Log the result or error prominently before returning it.
5. Refine error handling in `BRAIN/tools.py` to ensure all exceptions are caught and passed back to the router for consistent error logging.e
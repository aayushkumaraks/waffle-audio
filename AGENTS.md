# Workspace Rules

All agents and contributors working in this repository must follow these rules unconditionally.

## 1. Git Branching Discipline
- **Never push to the `main` branch.**
- Before making any code, test, documentation, or configuration changes, always create a new feature/fix/chore branch off `main` (e.g. `feat/<name>`, `fix/<name>`, `chore/<name>`) and perform all work on that branch.

## 2. Task Decomposition & Parallel Execution
- Before starting implementation, break every task into multiple discrete, individual subtasks.
- Execute independent subtasks **in parallel** while sequencing/chaining dependent subtasks in order.

## 3. Test-Driven Development (TDD)
- **Always write test cases first** before writing production implementation code.
- Follow the red-green-refactor cycle:
  1. Write focused tests describing the expected behavior and verify they fail for the expected reason (red).
  2. Implement the minimal production code needed to make the tests pass (green).
  3. Run the relevant test suite (`PYTHONPATH=. uv run pytest tests/`) and ensure everything passes before finishing.

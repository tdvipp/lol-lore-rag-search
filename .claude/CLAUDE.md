### Environment

1. Use `uv run` to run scripts within the virtual environment.
2. Always update `README.md` when you make architectural or setup changes to the codebase.

### Core Philosophy

**"Write code for senior engineers."** Optimize for density, pragmatism, and maintainability. Avoid didactic, tutorial-style code. Assume the reader understands Python natively.

---

### 1. Anti-AI Signatures: Logging & Tracing

* **Silent by Default:** Do not use `print()` or `logger.info()` to trace execution flow (e.g., no `logger.info("Entering function X")` or `logger.info("Data loaded successfully")`). 
* **Meaningful Logs Only:** Restrict logging to `logger.warning` or `logger.error` for exceptional states, deprecations, or anomalies. Only log `INFO` for major, slow lifecycle events (e.g., downloading weights, compiling a model).
* **Fail Fast, Native Traces:** Let standard Python exceptions raise naturally. Do not wrap code in `try/except` just to log a generic error message unless you are actually recovering from the state or adding critical context.

### 2. Comments & Documentation

* **Ban "What" Comments:** Never write inline comments explaining *what* the syntax is doing (e.g., do not write `# iterate over the list` or `# convert to tensor`). 
* **"Why" Only:** Reserve comments exclusively for explaining complex business logic, math derivations, or obscure workarounds/hacks.
* **Pragmatic Docstrings:** Use standard formats (Google/NumPy). Omit redundant descriptions. If a parameter is named `image_size: int`, do not write `image_size (int): The size of the image`. Only document non-obvious constraints (e.g., `image_size: int  # Must be a multiple of patch_size`).
* **Strict Typing over Comments:** Rely on Python type hints to serve as the primary source of documentation.

### 3. Architecture & Reusability

* **Single Source of Truth (DRY):** Never duplicate logic.
* **Pure Functions:** Prioritize functions with no side effects for easier testing.
* **Config Objects:** Use `dataclass` or `pydantic` models when arguments exceed 3-4 items. All hyperparameters must reside in a config object.
* **Drop Defensive Boilerplate:** Trust your type hints. Do not add runtime `isinstance` checks unless parsing raw user input at an API boundary.

### 6. Reviewer Experience & Maintenance

* **Automated Style:** Assume formatting is handled by **Ruff** and **Isort**. Do not manually format code in ways that tools will overwrite.
* **No Magic Numbers:** Replace raw numbers/strings with named Constants or `Enums` at the module level.
* **Explicit Imports:** Avoid `from module import *`.
* **Dead Code Elimination:** Never leave commented-out code blocks or unused imports/variables. 
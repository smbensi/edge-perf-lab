

def read_file(path):
    pass


def run_pytest(path):
    pass

TOOLS = [{
            "name": "read_file",
            "description" : "Read a text file from the repo and return its content (truncated to 10,000 chars).",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to the the repo root"}
                    },
                "required": ["path"],
                },
        },
        {
            "name": "run_pytest",
            "description" : "run tests on the code according to the given path",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to the repo root"}
                },
                "required": ["path"]
            }
        }
]

TOOL_FUNCS = {"read_file": read_file, "run_pytest": run_pytest}

def loop(stop_reason: str, tool, max_turn:int=10):
    i = 0
    while stop_reason == "tool_use" and i < max_turn:
        if tool in TOOLS:
            TOOLS[tool]{"function"}
            i+=1



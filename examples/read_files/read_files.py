import asyncio

from pydantic import BaseModel

from pipe_function import pipeline


# Pipeline schemas
class FileInput(BaseModel):
    name: str

class FileOutput(BaseModel):
    content: str

# Pipeline Tools
async def read(data: None, options: FileInput = None) -> FileOutput:
    if options is None:
        raise ValueError("name options must be provided for the read function.")

    with open(options.name, "r") as f:
        content = f.read()
    return FileOutput(content=content)

async def merge(data: FileOutput) -> FileOutput:
    # Merge the contents of the files
    merged_content = data.content
    return FileOutput(content=merged_content)


# Build the pipeline
pipe = pipeline.Pipeline(load_registry=False)
pipe.register_function(read)
pipe.register_function(merge)


# use with whatever agentic framework you want, e.g. Copilot
async def main() -> None:
    result = await pipe.run("read {name:'test1.txt'} && read {name:'test2.txt'} | merge")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())

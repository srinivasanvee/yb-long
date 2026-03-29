from agents import Agent, AgentOutputSchema, Runner

from models.schemas import IdeasOutput, VideoIdea

_idea_agent = Agent(
    name="IdeaGenerator",
    instructions=(
        "You are a YouTube content strategist. "
        "Generate exactly 3 distinct, compelling video ideas for the given topic. "
        "Each idea must have a strong hook sentence and a unique narrative angle. "
        "Vary the ideas — different formats, angles, or target audiences."
    ),
    model="gpt-5.4-nano",
    output_type=AgentOutputSchema(IdeasOutput, strict_json_schema=False),
)


async def generate_ideas(topic: str) -> list[VideoIdea]:
    result = await Runner.run(_idea_agent, f"Topic: {topic}")
    return result.final_output.ideas


if __name__ == "__main__":
    import asyncio

    ideas = asyncio.run(generate_ideas("the rise of artificial intelligence"))
    for i, idea in enumerate(ideas, 1):
        print(f"\n--- Idea {i} ---")
        print(f"Title: {idea.title}")
        print(f"Hook:  {idea.hook}")
        print(f"Angle: {idea.angle}")

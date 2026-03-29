import json

from agents import Agent, AgentOutputSchema, Runner

from models.schemas import JudgeVerdict, VideoIdea

_judge_agent = Agent(
    name="Judge",
    instructions=(
        "You are a senior YouTube channel manager evaluating video concepts. "
        "Score each idea from 0 to 10 on four criteria: "
        "originality (30% weight), audience_appeal (25% weight), "
        "producibility (25% weight), seo_potential (20% weight). "
        "Compute a weighted total score for each idea. "
        "Select the single best idea (highest weighted score) as the winner. "
        "Provide clear reasoning for your choice."
    ),
    model="gpt-5.4-nano",
    output_type=AgentOutputSchema(JudgeVerdict, strict_json_schema=False),
)


async def judge_ideas(ideas: list[VideoIdea], language: str = "en") -> JudgeVerdict:
    from utils.language import language_instruction
    ideas_json = json.dumps([idea.model_dump() for idea in ideas], indent=2)
    prompt = (
        f"Evaluate these 3 video ideas and pick the best one:\n{ideas_json}\n"
        f"{language_instruction(language)}"
    )
    result = await Runner.run(_judge_agent, prompt)
    return result.final_output


if __name__ == "__main__":
    import asyncio

    from models.schemas import VideoIdea

    sample_ideas = [
        VideoIdea(
            title="Why Your Brain Lies to You Every Day",
            hook="Every decision you think is rational is actually driven by hidden biases.",
            angle="Cognitive science meets everyday life",
            target_audience="Curious adults 25-45",
            estimated_duration="10-12 minutes",
        ),
        VideoIdea(
            title="The Hidden Math Behind Every Viral Video",
            hook="There's a formula for virality — and it's not what you think.",
            angle="Data-driven breakdown of social media algorithms",
            target_audience="Content creators and marketers",
            estimated_duration="8-10 minutes",
        ),
        VideoIdea(
            title="How to Think Like a Chess Grandmaster in Real Life",
            hook="Chess grandmasters see 20 moves ahead — here's how to apply that to your career.",
            angle="Strategic thinking frameworks for decision-making",
            target_audience="Professionals and students",
            estimated_duration="12-15 minutes",
        ),
    ]

    verdict = asyncio.run(judge_ideas(sample_ideas))
    print(f"Winner: {verdict.winning_idea.title}")
    print(f"Reasoning: {verdict.reasoning}")
    print(f"Scores: {verdict.scores}")

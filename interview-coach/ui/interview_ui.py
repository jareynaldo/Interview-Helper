"""UI module (Gradio): ask a question, record the answer, show results."""
import gradio as gr

from session import Session


def build_app() -> gr.Blocks:
    session = Session()

    def fmt_scores(result: dict) -> str:
        lines = [f"## Overall score: {result['overall'] if result['overall'] is not None else 'n/a'}"]
        for label, score in result["scores"].items():
            lines.append(f"- **{label}:** {score if score is not None else 'not scored'}")
        if result["feedback"]["strengths"]:
            lines.append("\n**Strengths:** " + ", ".join(result["feedback"]["strengths"]))
        for w in result["warnings"]:
            lines.append(f"\n> Warning: {w}")
        return "\n".join(lines)

    def analyze(video):
        if not video:
            return "Record an answer first.", [], "", {}
        result = session.analyze_answer(video)
        flags = [[w["rule"], w["flag"], w["tip"]] for w in result["feedback"]["weaknesses"]]
        explanation = "\n".join(f"- {line}" for line in result["explanation"]) or "No rules fired."
        transcript = next((f["value"] for f in result["facts"] if f["name"] == "transcript_text"), "")
        explanation += f"\n\n**Transcript:** {transcript or '(none)'}"
        return fmt_scores(result), flags, explanation, {f["name"]: f["value"] for f in result["facts"]}

    def next_q():
        return f"### {session.next_question()['text']}", None

    with gr.Blocks(title="Interview Coach - Group 19") as app:
        gr.Markdown("# Multimedia Interview Coach\nCIS4930 Group 19")
        question = gr.Markdown(f"### {session.current_question()['text']}")
        with gr.Row():
            with gr.Column():
                video = gr.Video(sources=["webcam"], include_audio=True, label="Record your answer")
                with gr.Row():
                    analyze_btn = gr.Button("Analyze answer", variant="primary")
                    next_btn = gr.Button("Next question")
            with gr.Column():
                scores = gr.Markdown()
                flags = gr.Dataframe(headers=["Rule", "Flag", "Tip"], label="Feedback", wrap=True)
        with gr.Accordion("Why? (rules that fired)", open=False):
            explanation = gr.Markdown()
        with gr.Accordion("Measured facts", open=False):
            facts = gr.JSON()

        analyze_btn.click(analyze, inputs=video, outputs=[scores, flags, explanation, facts])
        next_btn.click(next_q, outputs=[question, video])
    return app

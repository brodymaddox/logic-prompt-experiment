# Logic Prompt Experiment

I tested whether a system prompt full of formal logic rules makes a small model better at math. I gave Mistral the first 200 problems from the [GSM8K](https://github.com/openai/grade-school-math) training set, which is grade-school math word problems, and ran them three times with each prompt:

- **Control:** two sentences asking for accurate answers and clear reasoning.
- **Logic:** [system_prompt.txt](system_prompt.txt), which covers inference rules, proof techniques and common fallacies.

The logic prompt made it worse. Mistral got 50% right with the control prompt and 35% with the logic prompt. Part of that gap is length: about 1 in 6 logic answers were cut off by the 512-token limit, compared to about 1 in 50 for the control.

## Run it

1. Install [Ollama](https://ollama.com), then get the model: `ollama pull mistral`
2. `pip install requests matplotlib numpy`
3. Save GSM8K's [train.jsonl](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/train.jsonl) in this folder as `gsm8k.jsonl`
4. `python main.py`

It saves a report, the raw answers and charts in this folder, in files that start with `experiment_`.

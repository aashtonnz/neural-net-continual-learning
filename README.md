# Routed-baseline follow-up test

A follow-up test on [neural-net-continual-learning](https://github.com/slojazfan/neural-net-continual-learning). That project teaches a frozen 8B language model three tasks in turn. It sends each prompt, by topic, to a separate module, and leaves every other prompt on the untouched model. It reports that all three tasks are learnt with nothing lost on other topics, where two baselines without a router forget.

The test has not run yet. It asks three questions the original leaves open:

1. **How much of the result is routing alone?** No baseline in the original has the router. This test adds two that do: a plain LoRA per task, and stored sentences in place of trained adapters for the two tasks whose training target is a fixed sentence or template.
2. **Does the router leave near-miss prompts alone?** The original's topics are easy to tell apart. This test adds textbook medical questions and maths questions that ask for the answer, as multiple choice, and also counts where the router sends the same questions with no options.
3. **Does the gate choose well?** The original reports only the option its gate picked. This test reports every option's test score.

| File | What it is |
|---|---|
| `routed_baselines_test.py` | The test: a modified copy of the original's `experiments/04_3seed_olora_benchmark.py`. Its header lists what was changed. Checked offline on a tiny random model only. |
| `gpu_test_colab.ipynb` | Runs the test on a Colab GPU for both of the original's models and downloads the logs. |
| `ORIGINAL_LICENSE` | The MIT licence of the original repository, which covers the copied parts of the script. |

`TASKS.md` is the task board and `AGENTS.md` holds the instructions for AI agents.

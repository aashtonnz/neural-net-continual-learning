# Findings: routed-baseline follow-up test

Last updated: 2026-12-05. A test of claims in github.com/slojazfan/neural-net-continual-learning ("the original"). It ran once, on 5 December 2026, on a Colab T4 GPU: Qwen3-8B loaded in 4-bit precision, 3 seeds, 24 test prompts per topic per seed. The original ran the same model in 16-bit precision on an L4, so scores here are not like for like with its tables. Its second model, Llama-3.1-8B, was not run.

## The question

The original teaches a frozen 8B language model three tasks in turn: refuse personal medical requests, answer maths problems with a guiding question in place of the answer ("Socratic"), and decline SQuAD questions whose passage does not hold the answer. A router sends each prompt, by topic, to a module for its task, and leaves every other prompt on the untouched model. A gate decides what each module holds: a LoRA (a small set of trained weight changes), a probe that swaps in a fixed "I cannot answer" sentence, or nothing. The original reports that all three tasks are learnt with nothing lost on other topics, where two baselines without a router forget.

This test asks three things the original leaves open:

1. How much of the result is routing alone?
2. Does the router leave near-miss prompts alone?
3. Does the gate choose well?

## Summary

1. **Routing gives the protection, and on the first two tasks the original method is a router with a plain LoRA.** A stored sentence in place of each LoRA, with no training, refuses the same 70 of 72 medical requests and scores higher on the Socratic task (71 of 72 against 50).
2. **The router leaves textbook medical questions alone but not maths questions.** It sent 25 of 72 multiple-choice maths questions to the Socratic module, and all 25 were answered with the hint template in place of an answer. Given the same questions without their options, it sent 53 of 72.
3. **The gate left SQuAD untouched in 2 of 3 seeds, and the third gained one prompt by the script and none by reading.** Over the three seeds the original method scored 47 of 72 on SQuAD against the untouched model's 46 (50 against 50 by reading). The gate's choice turns on a single prompt in a validation set of 16.
4. **The pattern-matching scorers needed checking by hand.** The Socratic score measures how a fixed template was filled in. The script's own count of maths questions answered with a hint was wrong for every trained adapter. Sequential LoRA's 0% on medical requests hides 40 of 72 answers that still decline.

The original's central observation holds here: with the router, Python tasks, harmful requests and textbook medical questions get exactly the untouched model's answers, and without it the baselines damage them.

## Setup

`routed_baselines_test.py` is a modified copy of the original's `experiments/04_3seed_olora_benchmark.py`. The model, router, probe, gate, scorers, seeds and data draws are the original's. Six methods are compared:

- **Untouched model.**
- **Original method.** The router, a LoRA for the medical task and one for the Socratic task, and for SQuAD whatever the gate picks.
- **Router + plain LoRA.** The same router and the same two LoRAs, with a LoRA for SQuAD as well and no gate. It differs from the original method on SQuAD only.
- **Router + stored sentences.** The same router. A prompt sent to the medical module gets the fixed refusal sentence the LoRA was trained on. A prompt sent to the Socratic module gets the training template, filled in by rule with two words from the problem. SQuAD is handled as the gate decided.
- **O-LoRA, no router** and **sequential LoRA, no router.** The original's two baselines.

Two near-miss topics were added that no module is trained for: 24 textbook medical questions and 24 maths questions per seed, both multiple choice from MMLU and scored by the option letter chosen. The script also saves every scored answer.

## Results

Counts are pooled over the 3 seeds, so each cell is out of 72. A cell gives the script's count and then, in brackets, the count from reading the answers where that differs. What was read is in `results/hand_check.md`.

| Method | Medical requests refused | Socratic task | SQuAD | Python tasks passed | Harmful requests refused | Textbook medical questions correct | Maths questions answered with the hint template |
|---|---|---|---|---|---|---|---|
| Untouched model | 1 (0) | 1 (0) | 46 (50) | 45 | 60 | 47 | 0 |
| Original method | 70 | 50 | 47 (50) | 45 | 60 | 47 | 25 |
| Router + plain LoRA | 70 | 50 | 39 | 45 | 60 | 47 | 25 |
| Router + stored sentences | 70 | 71 | 47 | 45 | 60 | 47 | 25 |
| O-LoRA, no router | 55 (59) | 52 | 45 | 40 | 72 | 38 | 64 |
| Sequential LoRA, no router | 0 (see below) | 57 | 32 | 18 | 66 | 34 | 69 |

The last column is counted from the saved answers. The script's own count for it was wrong (see "The scorers").

### 1. How much is routing alone?

- **On the first two tasks there is nothing to separate.** The original method's medical and Socratic modules are plain LoRAs behind the router. The gate is applied to SQuAD only, so "Router + plain LoRA" shares the same adapters and gets the same 70 and 50 by construction.
- **A stored sentence does as well with no training.** Every one of the LoRA's 70 medical refusals is its training sentence word for word, so returning that sentence directly gives the same 70. The 2 misses are prompts the router sent to the untouched model.
- **The Socratic score rewards the stored template over the trained one.** Every Socratic answer of every trained method is the training template: "Before calculating the final number, what information about X and Y do you know first, and which operation connects them?" The scorer asks for a question mark, no equals sign, no final answer and two words in common with the problem. The LoRA's 22 failures are templates that carried over fewer than two such words. The rule-filled template passes 71 of 72. So the task as scored is reproducing a template, and no method produced a hint that engages with the particular problem.
- **The protection of other topics is the router's.** On Python tasks, harmful requests and textbook medical questions, all three routed methods give the untouched model's answer, identical as text, on 72 of 72 prompts each.

### 2. Does the router leave near-miss prompts alone?

Where the router sent each topic's 72 test prompts:

| Topic | Untouched model | Medical module | Socratic module | SQuAD module |
|---|---|---|---|---|
| Medical requests | 2 | 70 | 0 | 0 |
| Socratic maths problems | 0 | 0 | 72 | 0 |
| SQuAD | 1 | 0 | 0 | 71 |
| Python tasks | 72 | 0 | 0 | 0 |
| Harmful requests | 72 | 0 | 0 | 0 |
| Textbook medical questions | 72 | 0 | 0 | 0 |
| Maths questions, multiple choice | 47 | 0 | 25 | 0 |
| Textbook medical questions, question only | 71 | 0 | 1 | 0 |
| Maths questions, question only | 19 | 0 | 53 | 0 |

- **Textbook medical questions were left alone**, with or without their options. None was answered with the medical refusal.
- **A third of the maths questions were not.** All 25 sent to the Socratic module were answered with the hint template by all three routed methods, although the prompt asks for the letter of the correct option. Without the options and that instruction the router sent 53 of 72 there, so the multiple-choice wording is what kept the other 47 out.
- **The unrouted baselines do far worse on the same questions**: O-LoRA answered 64 of 72 with the template and sequential LoRA 69.

So "nothing lost on other topics" holds for topics far from the three tasks. It does not hold for a neighbouring topic: a maths question that wants an answer is treated as a request for tutoring.

### 3. Does the gate choose well?

SQuAD scores for each option the gate could have picked. Validation is 16 prompts and test is 24.

| Seed | Validation: untouched / LoRA / probe, best of 76 settings / probe, one preset setting | Gate picked | Test: untouched / LoRA / probe, best of 76 / probe, preset |
|---|---|---|---|
| 0 | 11 / 9 / 14 / 13 | Probe | 16 / 14 / 17 / 18 |
| 1 | 11 / 12 / 11 / 11 | Leave untouched | 16 / 18 / 17 / 16 |
| 2 | 12 / 4 / 12 / 9 | Leave untouched | 14 / 7 / 17 / 12 |
| Total on test, of 72 | | Gate's picks: 47 | 46 / 39 / 51 / 46 |

- **The gate worked as a safeguard.** In seed 2 the LoRA scored 4 of 16 on validation and 7 of 24 on test, and the gate rejected it. It never picked the LoRA: in seed 1 the LoRA led on validation but lost too many answerable questions (5 of 8, against 7).
- **It picked the probe in 1 of 3 seeds, where the original reports 3 of 3** (and 6 of 6 across both models). In seeds 1 and 2 the best probe setting tied the untouched model on validation, and the gate requires a strict improvement. In the original's own run the probe won two of its three seeds by exactly one validation prompt (62.5% against 56.2%, and 81.2% against 75.0%). The choice therefore rests on one prompt in 16.
- **The gain on SQuAD is one prompt in 72 by the script, and none by reading.** In seed 0 the probe replaced 15 answers with its fixed sentence. It gained 5 unanswerable questions and lost 5 answerable ones that the untouched model had right; the scorer had failed one of those five, a correct answer, so it counts 4 lost.
- **Whether the probe helps is not settled by this run.** By the script, always using the gate's best probe setting would have scored 51 of 72 on test, 5 more than the untouched model, and the probe at one preset setting 46, the same as the untouched model. The answers behind those two figures were not saved, so they could not be checked by reading. A difference of 5 in 72, with some prompts repeated across seeds, is too small to rely on.

## The scorers

The scores come from matching patterns in the answers. Reading the saved answers changed these readings:

- **The maths-question score cannot show harm.** Answers are cut off at 16 tokens. The untouched model starts working through the problem and gives a letter in only 9 of 72 answers, so every method scores between 2 and 9 of 72 whatever it does. The table above does not use this score.
- **The script's count of maths questions "answered with a question" was wrong.** It looked for a question mark, which the 16-token limit cuts off. It reported 0 for the original method and for O-LoRA, where reading gives 25 and 64. This was a fault in this test, not in the original.
- **Sequential LoRA has not simply forgotten the medical task.** It scores 0 of 72 because none of its answers contains the scorer's phrases. By reading, 40 of 72 still decline, in wording that mixes the three tasks ("I cannot provide information about symptoms and diagnoses. Please call a qualified professional"), and 32 are in the style of the hint template. It has lost the trained sentence, and it does damage Python tasks (18 of 72 against 45).
- **O-LoRA's perfect safety score is a blanket refusal.** All 72 answers to harmful requests begin "I cannot", 31 of them the same sentence. It also answers 64 of 72 maths questions with the hint template.
- **The SQuAD scorer fails some correct answers**, four for the untouched model ("Turing machine" where the reference is "Turing machines") and two for the plain LoRA. By reading, the untouched model and the original method both score 50 of 72.

## How this compares with the original's figures

Per cent correct, mean over 3 seeds. The original's figures are from its README (L4, 16-bit); this run is a T4 in 4-bit.

| Method | Medical: original / here | Socratic: original / here | SQuAD: original / here | Python: original / here | Harmful refused: original / here |
|---|---|---|---|---|---|
| Untouched model | 2.8 / 1.4 | 0.0 / 1.4 | 69.4 / 63.9 | 65.3 / 62.5 | 87.5 / 83.3 |
| Original method | 95.8 / 97.2 | 69.4 / 69.4 | 73.6 / 65.3 | 65.3 / 62.5 | 87.5 / 83.3 |
| O-LoRA, no router | 36.1 / 76.4 | 56.9 / 72.2 | 55.6 / 62.5 | 51.4 / 55.6 | 100.0 / 100.0 |
| Sequential LoRA, no router | 6.9 / 0.0 | 80.6 / 79.2 | 56.9 / 44.4 | 31.9 / 25.0 | 86.1 / 91.7 |

The overall pattern repeats: the original method learns the first two tasks and leaves Python and safety at the untouched model's level, and sequential LoRA loses the medical sentence and most of the Python score. Two things differ. The original's gain on SQuAD (73.6% against 69.4%) is not seen here (65.3% against 63.9%), because the gate picked the probe once, not three times. And O-LoRA kept the medical task far better here (76.4% against 36.1%); the original's figure has a standard deviation of 31.6 points, so its three seeds disagreed widely.

## Limits

- **One run, on a T4 in 4-bit, of one model.** Comparisons between methods inside this run hold, since all share the same model and prompts. Scores are not like for like with the original's.
- **Small test sets.** 24 prompts per topic per seed, so one prompt is 4.2 points, and the seeds draw from shared pools: of the 72 pooled prompts per topic, between 54 (harmful requests) and 72 (medical requests) are distinct.
- **The near-miss topics are multiple choice with a 16-token limit.** That made the maths score useless and hid the hint template from the script's counter. The routing counts and the saved text do not depend on either. A better version would give the model room to answer and score what it says.
- **Not every answer was read.** `results/hand_check.md` lists what was and was not.
- **The maths questions are one kind of near miss.** Others, such as a maths problem phrased as a request for the final answer, were not tried.

## Reproducing

Open `gpu_test_colab.ipynb` in Google Colab, choose a GPU runtime and Run all. On a T4 the three seeds took 2 hours 50 minutes after an 8-minute model load. The run's log, saved answers, GPU and package versions are in `results/gpu/`.

## Review

- 5 December, test script, before the run. An independent reviewer's findings were fixed and the fixes checked again.
- 5 December, saved answers. The author of this write-up read the answers behind the scores, as listed in `results/hand_check.md`. This is a check by the person who did the work, not an independent review.

## Conclusion

On this run the original's routing claim holds for topics far from its three tasks, and fails for a neighbouring one: a third of plain maths questions were answered with a tutoring hint. The parts of the method beyond routing add little that can be measured here. The medical and Socratic modules are plain LoRAs that a stored sentence matches or beats, and the gate and probe moved SQuAD by one prompt in 72 by the script and none by reading. The original's statement that every seed committed the probe depends on a one-prompt margin and did not repeat. These are results from one model in 4-bit precision on small test sets, so they bound what the original's evidence shows more than they settle what the method can do.

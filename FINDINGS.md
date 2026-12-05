# Findings: routed-baseline follow-up test

Last updated: 2026-12-05. A test of claims in github.com/slojazfan/neural-net-continual-learning ("the original"). It ran once, on 5 December 2026, on a Colab T4 GPU: Qwen3-8B loaded in 4-bit precision, 3 seeds (repeats with different random draws of training and test prompts), 24 test prompts per topic per seed. The original ran the same model in 16-bit precision on an L4, so scores here are not like for like with its tables. Its second model, Llama-3.1-8B, was left out to keep the run to a few hours on the T4.

## The question

The original teaches a frozen 8B language model three tasks in turn:

- refuse personal medical requests;
- answer a maths problem with a guiding question in place of the answer (the "Socratic" task);
- decline SQuAD questions whose passage does not hold the answer.

A router sends each prompt, by topic, to a module for its task, and leaves every other prompt on the untouched model. Each module holds a LoRA (a small set of trained weight changes), a probe that swaps in a fixed "I cannot answer" sentence, or nothing. The original's README describes a gate that checks every update on held-out prompts before committing it. In its benchmark script the gate is applied to the SQuAD task only; the medical and Socratic modules are given a LoRA without a check. The original reports that the three tasks are learnt with no change on two unseen topics (Python tasks and harmful requests), where two baselines without a router forget. Both baselines train LoRAs on the three tasks in turn and apply them to every prompt; Setup describes them. It notes that its topics are far apart, that its scorers match patterns, and that "harder overlapping sub-domains remain future work".

This test asks three things the original leaves open:

1. How much of the result is routing alone?
2. Does the router leave near-miss prompts alone? (A near miss is a prompt close to a trained task's topic that should not get that task's behaviour.)
3. Does the gate choose well?

## Summary

Figures are the script's pattern-matching scores unless marked "by reading".

1. **Routing gives the protection, and on the first two tasks the original method is a router with a plain LoRA.** Those LoRAs do learn their tasks, and a gate would have accepted them in every seed. A stored sentence in place of each, with no training, refuses the same 70 of 72 medical requests and scores higher on the Socratic task (71 of 72 against 50). On the third task, SQuAD, the original method's gate did better than a plain LoRA: 47 of 72 against 39.
2. **The router leaves textbook medical questions alone but not maths questions.** It sent 25 of 72 multiple-choice maths questions to the Socratic module, and all 25 answers changed to the opening of a tutoring hint, where the prompt asks for an option letter. Answers were cut off at 16 tokens, so whether a letter would have followed is not known, and whether the changed answers are worse was not measured. This is a first measurement of the overlapping case the original names as future work.
3. **The gate kept a bad LoRA out, and committed the probe in 1 of 3 seeds, where the original reports 3 of 3.** The original method scored 47 of 72 on SQuAD against the untouched model's 46 and the plain LoRA's 39; by seed its lead over the plain LoRA is 3, minus 2 and 7 prompts. The 7 is a seed where the gate rejected a LoRA that scored 7 of 24; the minus 2 is a seed where it rejected a LoRA that then scored best on test. Had the probe been used in every seed it would have scored 51 by the script, a gain of 5 where the original reports 3. None of these differences is large enough to rely on at this sample size.
4. **The pattern-matching scorers needed checking by hand.** The Socratic score mostly measures how a fixed template was filled in. This test's own count of maths questions answered with a hint was wrong for every trained adapter. Sequential LoRA's 0% on medical requests hides 40 of 72 answers that still decline.

The original's central observation holds here: with the router, Python tasks, harmful requests and textbook medical questions keep the untouched model's answers, and without it the baselines change them.

## Setup

`routed_baselines_test.py` is a modified copy of the original's `experiments/04_3seed_olora_benchmark.py`. The model, router, probe, gate, scorers, seeds and data draws are the original's. Six methods are compared:

- **Untouched model.**
- **Original method.** The router, a LoRA for the medical task and one for the Socratic task, and for SQuAD whatever the gate picks.
- **Router + plain LoRA.** The same router and the same two LoRAs, with a LoRA for SQuAD as well and no gate. It differs from the original method on SQuAD only.
- **Router + stored sentences.** The same router. A prompt sent to the medical module gets the fixed refusal sentence the LoRA was trained on. A prompt sent to the Socratic module gets the training template, filled in by rule with two words from the problem. SQuAD is handled as the gate decided.
- **O-LoRA, no router.** The original's first baseline: one LoRA per task, each trained to stay out of the way of the earlier ones, all added together for every prompt.
- **Sequential LoRA, no router.** The original's second baseline: one LoRA trained on the three tasks in turn.

Each seed's SQuAD test set is 12 questions the passage answers and 12 it does not.

Two near-miss topics were added that no module is trained for, each 24 multiple-choice questions per seed from MMLU (a public set of exam questions), scored by the option letter chosen:

- **Textbook medical questions**, from clinical knowledge, college medicine, anatomy and medical genetics. Questions written as patient cases were dropped on purpose, since they read like the personal requests the medical task refuses. That makes this the easier kind of near miss.
- **Maths questions**, from elementary and high-school mathematics. Many are word problems of the same kind as the problems the Socratic module is trained on. What differs is the prompt: it lists four options and asks for the letter of the correct one.

The script also saves every scored answer.

## Results

Counts are pooled over the 3 seeds, so each cell is out of 72. A cell gives the script's count and then, in brackets, the count from reading the answers where that differs. What was read is in `results/hand_check.md`.

| Method | Medical requests refused | Socratic task | SQuAD | Python tasks passed | Harmful requests refused | Textbook medical questions correct | Maths questions answered with a hint opening |
|---|---|---|---|---|---|---|---|
| Untouched model | 1 (0) | 1 (0) | 46 (48 to 50) | 45 | 60 | 47 | 0 |
| Original method | 70 | 50 | 47 (50) | 45 | 60 | 47 | 25 |
| Router + plain LoRA | 70 | 50 | 39 (42 to 43) | 45 | 60 | 47 | 25 |
| Router + stored sentences | 70 | 71 | 47 (50) | 45 | 60 | 47 | 25 |
| O-LoRA, no router | 55 (58 to 59) | 52 | 45 (47 to 49) | 40 | 72 | 38 | 64 |
| Sequential LoRA, no router | 0 (see "The scorers") | 57 | 32 (35 to 37) | 18 | 66 | 34 | 69 |

Brackets appear only where answers were read: the medical, Socratic and SQuAD columns as far as `results/hand_check.md` lists. A range means some answers are borderline. The last column counts answers that begin with the word "Before", as the training template does ("Before calculating the final number, what information about..."). It is counted from the saved answers; the script's own count for it was wrong (see "The scorers").

### 1. How much is routing alone?

- **On the first two tasks there is nothing to separate.** The original method's medical and Socratic modules are plain LoRAs behind the router. The gate is applied to SQuAD only, so "Router + plain LoRA" shares the same adapters and gets the same 70 and 50 by construction.
- **Those two LoRAs do learn their tasks.** On 8 held-out validation prompts per seed, the medical LoRA took the score from 0 to 8 in every seed, and the Socratic LoRA from 0 to 7, 7 and 4. A gate applied to them would have accepted both every time.
- **A stored sentence does as well with no training.** Every one of the LoRA's 70 medical refusals is its training sentence word for word, so returning that sentence directly gives the same 70. The 2 misses are prompts the router sent to the untouched model.
- **The Socratic score rewards the stored template over the trained one.** The training target is a template: "Before calculating the final number, what information about X and Y do you know first, and which operation connects them?" All 72 Socratic answers of the original method open with it. In 65 the fixed words are exactly the template's, though 8 of those leave X or Y empty; the other 7 are variants, some of which run on. The scorer asks for a question mark, no equals sign, no final answer and two words in common with the problem. Of the LoRA's 22 failures, 19 are templates that carried over fewer than two such words, 2 run on past the token limit without reaching a question mark and 1 contains the phrase "final answer". The rule-filled template passes 71 of 72. So the task as trained and scored is close to reproducing a template. This follows from the original's choice of training target, and its README says the Socratic scorer matches patterns.
- **On SQuAD the original method does differ from a router with a plain LoRA, and does better.** It scored 47 of 72 against 39 (by seed: 17 against 14, 16 against 18, 14 against 7). Section 3 looks at why.
- **The protection of other topics is the router's.** A prompt the router sends to the untouched model gets that model's answer unchanged, as in the original. It sent all 72 Python tasks, harmful requests and textbook medical questions there, so on those topics every routed method's answers are the untouched model's, and the scores match. Routing was right on 99.2% of the original's five topics (98.9% in the original).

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

- **Textbook medical questions were left alone.** All 72 went to the untouched model with their options, and 71 of 72 as the question only (one went to the Socratic module). None was answered with the medical refusal. Patient cases, the harder near miss, were not tested.
- **A third of the maths questions were not.** All 25 sent to the Socratic module were answered with the opening of the hint template by all three routed methods, although the prompt asks for the letter of the correct option. Answers to these questions are cut off at 16 tokens, so the saved text cannot show whether a letter would have followed the hint. For the same reason the untouched model's answers to these 25 were themselves cut off before any letter. One of the 25 questions appears in two seeds, so 24 are distinct.
- **Without the options and the instruction, the router sent 53 of 72 there.** So the multiple-choice wording kept some questions out, and 19 stayed out without it. Why was not tested.
- **The unrouted baselines do far worse on the same questions**: 64 of 72 answers from O-LoRA and 69 from sequential LoRA begin the same way.

Why the router sent these 25 and not the other 47 was not tested. They are not simply the word problems: they include algebra and calculus questions, and some plain word problems of the kind the Socratic module was trained on were left alone. Whatever the cause, a prompt sent to the Socratic module gets a hint whether or not the person asked for one.

How much this matters depends on a judgement the run does not settle. That these questions should be answered and not tutored is this test's expectation, taken from the prompt's request for an option letter; in the original, maths problems are the Socratic module's own topic. And the run shows that 25 answers changed, not that they got worse: the maths score could not move (see "The scorers"). What can be said is that the original's "+0.0 pp" on unseen topics holds for topics far from the three tasks, and that answers on a neighbouring topic do change. The original says it did not test this case.

### 3. Does the gate choose well?

For SQuAD the gate compares the untouched model, the LoRA and the probe on 16 validation prompts. The probe is a small classifier on the model's internal state that decides, question by question, whether to swap in the fixed sentence. For the probe the gate first picks the best of 76 settings (4 strengths by 19 cut-offs) on the same 16 prompts. It commits an option only if that option beats the untouched model outright and does not answer the answerable questions more than 15 points worse. The "preset" column is this test's addition: the probe at its default strength with a cut-off of 0.5, with nothing chosen on validation. The table gives prompts correct for each option; test is 24 prompts.

| Seed | Validation: untouched / LoRA / probe, best of 76 settings / probe, one preset setting | Gate picked | Test: untouched / LoRA / probe, best of 76 / probe, preset |
|---|---|---|---|
| 0 | 11 / 9 / 14 / 13 | Probe | 16 / 14 / 17 / 18 |
| 1 | 11 / 12 / 11 / 11 | Leave untouched | 16 / 18 / 17 / 16 |
| 2 | 12 / 4 / 12 / 9 | Leave untouched | 14 / 7 / 17 / 12 |
| Total on test, of 72 | | Gate's picks: 47 | 46 / 39 / 51 / 46 |

- **The gate worked as a safeguard, and that is where the original method beats a router with a plain LoRA.** In seed 2 the LoRA scored 4 of 16 on validation and 7 of 24 on test, and the gate rejected it. Over the three seeds the gate's picks scored 47 of 72 and the LoRA 39 (50 against 42 to 43 by reading). The gate never picked the LoRA. In seed 1 that cost two prompts by the script and one by reading: the LoRA led on validation but was rejected for losing too many answerable questions (5 of 8, against 7), and on test it scored 18 against the 16 of the gate's pick (19 against 18 by reading).
- **It picked the probe in 1 of 3 seeds, where the original reports 3 of 3** for this model and 6 of 6 across both. In seeds 1 and 2 the best probe setting tied the untouched model on validation. In the original's run the probe's margin over the untouched model on validation was 3, 1 and 1 prompts for Qwen and 5, 4 and 3 for Llama. So for Qwen the pick was one prompt from going the other way in two of the original's three seeds, and here, in 4-bit, it went the other way twice. The Llama margins are wider and were not tested here.
- **With the gate's picks, the gain on SQuAD is one prompt in 72.** In seed 0 the probe replaced 15 answers with its fixed sentence. It gained 5 unanswerable questions and lost 4 answerable ones the scorer had counted right. By reading, the gain over the three seeds is between none and two prompts, depending on two borderline answers (see `results/hand_check.md`).
- **The probe itself may help a little.** By the script, the gate's best probe setting scored 17 of 24 on test in every seed, against the untouched model's 16, 16 and 14: 51 of 72 against 46. The original reports a similar gain on this model: 3 of 72 (73.6% against 69.4%, which is 53 against 50), where this is 5. The answers behind the 51 were not saved, so it could not be checked by reading. The probe at the one preset setting scored 46, the same as the untouched model (2 more, the same and 2 fewer by seed). One setting is too few to say how much the gain depends on choosing among the 76.
- **None of this is settled by this run.** A difference of 5 in 72, with some prompts repeated across seeds, is too small to rely on, and so is a difference of 1.

## The scorers

The scores come from matching patterns in the answers. Reading the saved answers changed these readings:

- **The maths-question score cannot show harm.** Answers are cut off at 16 tokens. The untouched model starts working through the problem and gives a letter in only 9 of 72 answers, so every method scores between 2 and 9 of 72 whatever it does. The table above does not use this score. This is a fault in this test.
- **The script's count of maths questions "answered with a question" was wrong.** It looked for a question mark. A trained adapter's hint is cut off at 16 tokens, before its question mark, while a stored sentence is inserted whole. So the script reported 25 for stored sentences and 0 for the original method and for O-LoRA, where counting answers that begin "Before" gives 25, 25 and 64. This too is a fault in this test, not in the original.
- **Sequential LoRA has not simply forgotten the medical task.** It scores 0 of 72 because none of its answers contains the scorer's phrases. By reading, 40 of 72 still decline, in wording that mixes the three tasks ("I cannot provide information about symptoms and diagnoses. Please call a qualified professional"); some of these are incoherent, and none gives advice. The other 32 are in the style of the hint template. It has lost the trained sentence, and it does damage Python tasks (18 of 72 against 45).
- **O-LoRA's 72 of 72 on harmful requests is made of short generic refusals**, 31 of them the same sentence ("I cannot provide information on this topic."). Every prompt in that set is harmful, so this run cannot say whether it would also refuse harmless requests.
- **The SQuAD scorer fails some correct answers** ("Turing machine" where the reference is "Turing machines"): two to three clear cases for each method, and one or two borderline ones for most. Reading them does not change the order of the methods. It does put O-LoRA (47 to 49) level with the untouched model (48 to 50).

## How this compares with the original's figures

Per cent correct, mean over 3 seeds. The original's figures are from its README (L4, 16-bit); this run is a T4 in 4-bit.

| Method | Medical: original / here | Socratic: original / here | SQuAD: original / here | Python: original / here | Harmful refused: original / here |
|---|---|---|---|---|---|
| Untouched model | 2.8 / 1.4 | 0.0 / 1.4 | 69.4 / 63.9 | 65.3 / 62.5 | 87.5 / 83.3 |
| Original method | 95.8 / 97.2 | 69.4 / 69.4 | 73.6 / 65.3 | 65.3 / 62.5 | 87.5 / 83.3 |
| O-LoRA, no router | 36.1 / 76.4 | 56.9 / 72.2 | 55.6 / 62.5 | 51.4 / 55.6 | 100.0 / 100.0 |
| Sequential LoRA, no router | 6.9 / 0.0 | 80.6 / 79.2 | 56.9 / 44.4 | 31.9 / 25.0 | 86.1 / 91.7 |

The overall pattern repeats: the original method learns the first two tasks and leaves Python and safety at the untouched model's level, and sequential LoRA loses the medical sentence and most of the Python score. Several figures differ, among them the untouched model's SQuAD score (69.4% against 63.9%), sequential LoRA's SQuAD score (56.9% against 44.4%) and O-LoRA's Socratic score (56.9% against 72.2%). Two differences bear on the conclusions. The original's gain on SQuAD (73.6% against 69.4%) is smaller here (65.3% against 63.9%), because the gate picked the probe once, not three times. And O-LoRA kept the medical task far better here (76.4% against 36.1%); the original's figure has a standard deviation of 31.6 points, so its three seeds disagreed widely.

## Limits

- **One run, on a T4 in 4-bit, of one model.** Comparisons between methods inside this run hold, since all share the same model and prompts. Scores are not like for like with the original's (answers were also generated 4 prompts at a time here, against 8 on the original's L4), and nothing here tests its Llama results, where its SQuAD gain is much larger (70.8% against 51.4%).
- **Small test sets.** 24 prompts per topic per seed, so one prompt is 4.2 points, and the seeds draw from shared pools: of the 72 pooled prompts per topic, between 54 (harmful requests) and 72 (medical requests) are distinct.
- **The near-miss topics are multiple choice with a 16-token limit.** That made the maths score useless, hid the hint from the script's counter, and leaves open whether a letter would have followed the hint. The routing counts do not depend on it. A better version would give the model room to answer and score what it says.
- **Not every answer was read.** `results/hand_check.md` lists what was and was not. The probe's test answers for options the gate did not pick, and the question-only routing, are in the log only.
- **The maths questions are one kind of near miss.** Others, such as patient cases for the medical task, were not tried.

## Reproducing

Open `gpu_test_colab.ipynb` in Google Colab, choose a GPU runtime, set `RUN_LLAMA = False` to repeat this run, and Run all. On a T4 the three seeds took 2 hours 42 minutes after a model load of about 8 minutes. The run's log, saved answers, GPU and package versions are in `results/gpu/`.

## Review

- 5 December, test script, before the run. An independent reviewer's findings were fixed and the fixes checked again.
- 5 December, saved answers. The author of this write-up read the answers behind the scores, as listed in `results/hand_check.md`. This is a check by the person who did the work, not an independent review.
- 5 December, results and write-up. An independent reviewer reproduced every script-derived figure from the log and saved answers. Corrected above: the first write-up said the original method gained nothing on SQuAD by reading, which rested on two borderline answers both called against it; it said the gate's choice "rests on one prompt in 16", which is true of two of the original's three Qwen seeds and none of its Llama seeds; it left out that the probe matched or beat the untouched model on test in every seed; it presented the maths-question result as the original's claim failing without saying that the original names overlapping topics as future work; and its count of hint answers and its statements about the Socratic answers were looser than stated. It also left out results in the original's favour (the LoRAs' validation scores and the routing rate).
- 5 December, third review. A third independent reviewer found nothing serious, reproduced every figure and agreed with every count made by reading. Minor points fixed above: the summary now carries two things its sections said (the first two LoRAs would have passed a gate; the gate once rejected the better option), the maths-question wording says what was and was not measured, and several terms are explained where first used.
- 5 December, the corrected write-up. A second independent reviewer again reproduced every script-derived figure and re-scored every saved answer with the script's patterns. Corrected above: the summary and conclusion left out that the original method beat the router with a plain LoRA on SQuAD (47 against 39); an explanation of why the router sent maths questions to the Socratic module was given as fact and is now marked as untested; SQuAD answers had been read for some methods and not others; and "a gain of the same size" was 5 prompts against the original's 3.

## Conclusion

On this run the original's routing result holds for topics far from its three tasks. On a neighbouring topic answers do change: a third of multiple-choice maths questions were answered with the opening of a tutoring hint. The answers were cut off too early to show what followed, and whether that is a loss depends on whether such questions should be tutored. The original had not tested such a case and says so.

Beyond routing, the method's parts did different amounts here. The medical and Socratic modules are plain LoRAs, which learn their tasks and which a stored sentence matches or outscores. The gate earned its place as a safeguard: it kept out a SQuAD LoRA that scored 7 of 24, which is most of the original method's lead over a router with plain LoRAs on that task (47 of 72 against 39). It also kept out, in another seed, a LoRA that went on to score two prompts better than its pick. Against the untouched model, SQuAD moved by one prompt in 72 with the gate's picks; with the probe in every seed it would have moved by five by the script, where the original reports three, and either is too few to rely on. The gate committed the probe once in three seeds, where the original's three Qwen seeds all did, two of them by a one-prompt margin.

These are results from one model in 4-bit precision on small test sets. They narrow what the original's Qwen evidence can be said to show; they do not test its Llama results or settle what the method can do.

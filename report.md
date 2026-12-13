---
title: Homework 4 -- Small LMs for Ukrainian Grade-5 Math
author: Mykhasiak Yarema
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Task

The task was about to make **Gemma-3-4B-it** or **MamayLM-Gemma-3-4B-IT** solve excersices and problems from 5 class of school in Ukrainian (29 skills: arithmetic, fractions, decimals, units, percents, equations, geometry). The metric is exact the same answer format: an integer, a decimal with a dot, or a reduced fraction `a/b`. There are 1,526 train problems and 3,561 test problems

A fixed **validation split** was made: 10 problems per skill, 290 in total. One validation problem is 0.34 pts

**Tool use.** The model writes a short Python program and solve the task by it. The sandbox has a time limit and only `Fraction`/`Decimal`. Its result is converted to the format which is required. The model does all the reasoning; the code only does the arithmetic

## 1. Inference and prompting (part 1)

| Strategy (validation accuracy) | Gemma | MamayLM |
|---|---|---|
| S1 direct answer | 45.9 | 42.1 |
| S2 chain-of-thought (CoT) | 76.6 | 82.8 |
| S3 few-shot CoT | 93.8 | 93.1 |
| S4 PoT, zero-shot | 79.7 | 80.7 |
| **S5 PoT, few-shot** | 92.1 | **94.8** |
| S6 self-consistency (5 samples) | 93.1 | 94.5 |

The **few-shot examples** are the model's own correct solutions on a separate subset (6 per skill). Without reasoning answers are far worse, then otherwise. With few-shot examples, PoT and CoT have quiet similar results, but PoT removes arithmetic fails. The remaining errors were mostly **format and convention** errors, not reasoning errors:
- the fractional part of a mixed number written as `0.142857143` instead of `1/7`
- "неповна частка" returned as a fraction
- "the largest number that can reduce the fraction" returned as some common factor instead of the GCD
- tonnes and centners are mixed up

The weakest skills were F-MIXED (50%), F-REDUCE and U-MASS (70%). The best setup is **MamayLM S5: validation 94.83%, Kaggle public 0.95411**

## 2. Fine-tuning (part 2 + part 3)

**Training data.** Each training example is  pair of task and verified program-solver:
1. **Teacher:** Qwen3-4B-Instruct-2507 writes PoT programs. A program is saved only if its answer is same as from train dataset (rejection sampling: greedy, then 2 sampled retries)
2. **Gap filling (tried, no effect):** for the 14 problems, with which teacher didn`t cope, MamayLM's own few-shot solutions were used. It solved none of them, so nothing was added
3. Result: **1,228 of 1,236** train-pool problems (99.4%) have a verified program with solution. This is the FT-1 training set

**Training.** QLoRA on MamayLM with Unsloth + TRL `SFTTrainer`:
- LoRA r=16, α=16;
- learning rate 2e-4, 2 epochs, effective batch size 16;
- max length 512, AdamW 8-bit;
- loss on the response only.

| Setup | Validation | Kaggle public |
|---|---|---|
| Best prompting (MamayLM S5, 6 demos per prompt) | 94.83% | 0.95411 |
| **FT-1** (teacher + gap-fill, train pool), greedy | **99.31%** | 0.98970 |
| FT-1, 5 samples + majority vote | 98.97% | **0.99157** |

Fine-tuning gives **+4.5 pts** on validation. It also makes inference cheaper, because the prompt has no examples. 21 of 29 skills were already at 100%. The gains are exactly the convention errors we described in part 1:
- F-MIXED 50 - 100;
- F-REDUCE 70 - 90;
- U-MASS 70 - 90;
- P-PCT, EQ-MUL, N-DIVREM, U-LEN 90 - 100.

The model learned adout the answer formats from the verified programs, without which prompt could not do

On validation, voting is one problem worse then greedy, which is within noise. On the larger public set voting is better, so it is the final submission

**Published model:** LoRA adapter with a model card on Hugging Face: `https://huggingface.co/d1mdeV/mamaylm-4b-ukr-math-pot-lora`.

## 3. Extra work (bonus)

- **Synthetic data we generated (FT-2)**
    - We wrote generators for all 29 skills. They produced 1,740 new problems with exact answers; 95 duplicates were dropped. No external data or original task generators, only code, that generated
    - The teacher's programs were verified the same way: **1,734 of 1,740**
    - Overall accuracy didn`t change (99.31% = FT-1), but the error changed: FT-2 is **100% on F-REDUCE and U-MASS**, which are exactly FT-1's weak place. It is worse on U-TIME and P-PCT (90%)
    - With equal accuracy, FT-1 was kept
- **Format clean-up.** An enormous fraction can be got from `Fraction(<float>)`, for instance, `Fraction(384/0.6)`. Such a result is round to the nearest simple fraction (`640`)
- **Adaptive self-consistency.** Where program in which all 6 cached answers disagree, the model writes 16 more programs, and we take the vote over all these 22. Checked on validation first. The public score did not change: all votes agree on the same wrong answer, so more votes cannot fix them

## 4. Remaining errors and conclusions

FT-1 with voting makes **3 errors out of 290** on validation, all "other":
- U-MASS "60 ц у тонни" - 60 instead of 6;
- F-REDUCE 63/99 - 11 instead of 9;
- F-REDUCE 15/60 - 4 instead of 15.

12 out of 22 greedy-vs-voting disagreements on the test set consist of the same question types (F-REDUCE alone: 11)

Conclusions:
1. For a 4B model, **tool use + distillation of verified programs** performs much better result than prompt engineering
2. Most of the gap was the answer format of the dataset, but not maths or solutions
3. After fine-tuning, extra inference compute doesn`t give significant results: 5-sample voting adds 0.002 on public, and adaptive voting with 16 more samples adds nothing. The errors, that remained, are systematic, so further gains comes from training data, but not from inference

**Code:** `HW4_part1.ipynb` (EDA, prompting), `HW4_part2.ipynb` (synthetic generators, teacher data), `HW4_part3.ipynb` (fine-tuning, HF upload, submissions).
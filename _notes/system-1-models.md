---
layout: notes
title: "System-1 models"
description: "How a System-1 model answers a typed question about some text in one forward pass: the encoder, the choice, score and yes or no heads, the cost compared with an LLM, what its probabilities should mean, and what the top models on JevBench do."
date: 2026-12-11
tags: ["llm", "system-1", "calibration"]
published: true
extra_css:
  - /assets/css/transformer.css
  - /assets/css/gpu.css
---

## Contents

<div class="ia-toc" markdown="1">

- [Example](#example)
- [System-1 models](#system-1-models)
- [Reading the whole input](#reading-the-whole-input)
- [Yes or no questions](#yes-or-no-questions)
- [Choice questions](#choice-questions)
- [Score questions](#score-questions)
- [The whole model](#the-whole-model)
- [Reading the answer from a decoder](#reading-the-answer-from-a-decoder)
- [Cross-encoders and bi-encoders](#cross-encoders-and-bi-encoders)
- [Cost compared with an LLM](#cost-compared-with-an-llm)
- [Calibration](#calibration)
- [Ranking](#ranking)
- [Known failures](#known-failures)
- [Architectures in use](#architectures-in-use)
- [Top models on JevBench](#top-models-on-jevbench)
- [References](#references)

</div>

## Example

A support system gets this ticket, which is the example for the whole note:

```
Hi, I was charged twice for my March order #4821. Please refund the extra
₹2,499. Also, your app has been down since this morning, which is very
annoying because I can't track my other orders.
```

The program needs three answers: which department gets the ticket (billing, technical or sales), how urgent it is from 1 to 5, and whether the customer asks for money back. It needs each answer in a fixed shape, with a number that says how sure the answer is, so that it can act alone on clear tickets and send the rest to a person.

A large LLM such as Claude Opus at high effort answers all three questions well, but it's slow and costly. It thinks for hundreds or thousands of tokens before it answers, so one ticket can take several seconds and cost as much as a long chat reply. Structured outputs can make it return typed JSON, by allowing only the tokens that fit a schema, but it still writes the answer one token per forward pass. A probability written in the JSON is also just more text, and it isn't tied to how often the model is right. Kahneman called fast, automatic thinking System 1 and slow, step by step thinking System 2, and I wrote more about the two modes in people and in LLMs in [an earlier post](/_posts/learning.html#fast-thinking-and-slow-thinking).{% include components/sidenote.html id="sn-kahneman" label="1" text="In [Thinking, Fast and Slow](https://en.wikipedia.org/wiki/Thinking,_Fast_and_Slow) (2011). He took the names from the psychologists Keith Stanovich and Richard West." %} An LLM that reasons before it answers works like System 2, and the three questions about the ticket need something that works like System 1.

## System-1 models

A System-1 model maps an input to a typed answer in one forward pass, without writing text.{% include components/sidenote.html id="sn-guide" label="2" text="The name and the three types of question follow [The Hitchhiker's Guide to System 1 Models](https://arxiv.org/abs/2610.33775) (Roitman, 2026)." %} The input has a state `s`, which is the text the answer is about (here the ticket), and a task `τ`, which is the question with its type and its allowed answers. There are three types of question:

| Type | Asks | Returns | Example |
|---|---|---|---|
| Choice | Which of these options? | A probability for each option | Which department? |
| Score | Where on this scale? | A value between $\ell$ and $u$ | How urgent, from 1 to 5? |
| Noul | Is this statement true? | One probability | Does the customer ask for money back? |

A request for the ticket could look like the JSON below. The format is made up for this note.

```json
{
  "department": {"type": "choice", "options": ["billing", "technical", "sales"]},
  "urgency":    {"type": "score",  "criteria": ["1", "2", "3", "4", "5"]},
  "is_refund":  {"type": "noul",   "criteria": {"true": "asks for money back",
                                                "false": "doesn't ask for money back"}}
}
```

A score and a noul answer can both be a number between 0 and 1. A noul answer of 0.6 to "the ticket is urgent" means a 60% chance that the ticket is urgent. A score of 0.6 on a scale from 0 to 1 means the ticket is fairly urgent, and the model may be very sure of that.

The model has two parts. An encoder turns the state and the task into vectors, and a small layer called a head turns a vector into the answer. Each type of question has its own head.

## Reading the whole input

The model in the [transformer note](/notes/transformer.html) uses causal attention, so each token sees only the tokens before it. A language model needs the mask because it guesses each next token, but a System-1 model doesn't guess tokens, and the mask hurts it. Take a ticket that ends with a correction:

```
Please refund the extra ₹2,499. Actually, never mind, the second charge
disappeared this morning.
```

With causal attention, the token `refund` never sees `never mind`, and only the last token has seen the whole ticket. An encoder uses bidirectional attention, where every token sees every other token, so the vector for `refund` also knows the refund was taken back. Encoders of this kind come from [BERT](https://arxiv.org/abs/1810.04805) (Devlin and others, 2018), which was trained by hiding tokens behind a `[MASK]` token and guessing them from both sides.{% include components/sidenote.html id="sn-mlm" label="3" text="BERT hid 15% of the tokens and used the same cross-entropy loss as a language model, only at the hidden positions." %}

BERT puts a `[CLS]` token at the start of every input. In an encoder, `[CLS]` attends to every token in every layer, so its final vector summarizes the whole input. The note calls that vector `h`.

## Yes or no questions

A noul head is one linear layer with a single output, followed by a sigmoid, which maps any number to a value between 0 and 1:

$$
p = \sigma(w_n \cdot h + b_n), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
$$

$p$ is the probability that the statement is true. The head is trained with binary cross-entropy, $-y \log p - (1 - y)\log(1 - p)$, where $y$ is 1 when the statement is true and 0 when it isn't.

## Choice questions

The simplest choice head is a linear layer with one output per option, followed by a softmax:

$$
p(o_i \mid s) = \mathrm{softmax}(W_c h + b_c)_i
$$

The shape of $W_c$ is fixed in training, but the options come with each request, e.g., three departments today and five tomorrow. Padding fixes the count, but the word `billing` still never enters the formula. Row 1 of $W_c$ learned what the first option meant in training, and it scores the first slot the same way whatever text the request puts there.

The fix is to put the option text into the input, with a `[MASK]` token after each option:

```
[CLS] ticket text [SEP] Which department?
[SEP] billing [MASK] technical [MASK] sales [MASK]
```

`[SEP]` separates the parts. The encoder gives each `[MASK]` a vector $h_i$ that has seen the ticket, the question and its option. One shared weight vector $w$ turns each $h_i$ into a logit, and a softmax runs over however many options the request sent:

$$
p(o_i \mid s) = \frac{e^{w \cdot h_i}}{\sum_j e^{w \cdot h_j}}
$$

[![The input tokens are [CLS], the ticket text, [SEP], the question, [SEP], and then billing, technical and sales, each followed by a [MASK] token. The encoder reads all of them. The vectors h1, h2 and h3 at the three [MASK] positions each get a logit from the same vector w, 2.9, 0.1 and -1.0, and a softmax over the three gives billing 0.93, technical 0.06 and sales 0.02]({{ '/assets/images/s1-choice-head.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/s1-choice-head.svg' | relative_url }})

## Score questions

The simplest score head stretches a sigmoid over the scale:

$$
\hat{s} = \ell + \sigma(w_s \cdot h + b_s)\,(u - \ell)
$$

A single number says nothing about how sure the model is. A model that is sure the urgency is 3 and a model that thinks it's either 1 or 5, with even odds, can both return $\hat{s} = 3$. A better head gives a probability for each level and reports the expected value, $\hat{s} = \sum_k k \, p_k$. A sure model gives something like $[0, 0.05, 0.9, 0.05, 0]$, and the unsure one gives something like $[0.45, 0.05, 0, 0.05, 0.45]$, so the program can see the difference.

The loss should know the levels are in order. If the true urgency is 4, cross-entropy charges a model that bets on 5 the same as one that bets on 1, because it looks only at the probability on 4. The ranked probability score compares cumulative probabilities $F_k = p_1 + \dots + p_k$ with the cumulative true answer $O_k$, which is 0 below the true level and 1 from it up:

$$
\mathrm{RPS} = \frac{1}{K - 1} \sum_{k=1}^{K-1} (F_k - O_k)^2
$$

A bet on 5 misses only the last cumulative sum, and a bet on 1 misses three of them.

## The whole model

The type of each question picks its head. The step is a plain lookup in code, `heads[task["type"]]`, with no learned weights, and it never looks at the ticket. The caller has to state the type, because the labels `[low, medium, high, critical]` could be four options or four levels of a scale, and the type decides both the loss and the shape of the answer.

[![The ticket and its three questions go into the encoder, which uses bidirectional attention. The vector h goes to the head selector, which looks up the type of each question and sends it to the choice head, the score head or the noul head. The choice head gives billing 0.93, technical 0.06 and sales 0.02, the score head gives an urgency of 4.1, and the noul head gives p = 0.97]({{ '/assets/images/s1-overview.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/s1-overview.svg' | relative_url }})

One encoder pass gives the vectors for all three questions. The encoder holds almost all the weights, e.g., ModernBERT-large has about 395 million, and each head is one or two small layers.

## Reading the answer from a decoder

A decoder LLM can also be a System-1 model, if the program reads the probabilities of its next token instead of letting it write. The models at the top of JevBench work this way.

The program writes the state, the question and the options into the prompt, with a letter in front of each option:

```
Ticket: Hi, I was charged twice for my March order #4821 ...
Question: Which department should handle this ticket?
A. billing
B. technical
C. sales
Answer:
```

The decoder runs one forward pass over the prompt, the same as a prefill. With causal attention only the last position has seen the whole prompt, so the program uses the vector there, right after `Answer:`. The next-token layer turns that vector into a logit for every token in the vocabulary, about 150,000 of them. An LLM would sample a token from them and keep writing, but the program keeps only the logits of `A`, `B` and `C` and takes a softmax over those three.

[![The prompt tokens, from the ticket text to the options A. billing, B. technical and C. sales and the final token Answer:, go through the decoder. The vector h at the last position goes through the next-token layer, which gives a logit for every token in the vocabulary. The logits for A, B and C, 3.1, 0.3 and -0.8, are kept, and the logits for other tokens such as The, technical and Based are dropped. A softmax over the three kept logits gives billing 0.93, technical 0.06 and sales 0.02]({{ '/assets/images/s1-decoder-readout.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/s1-decoder-readout.svg' | relative_url }})

So the choice head is the three rows of the next-token layer that belong to the letters. The other two types of question become letters too. A noul question becomes two options, true and false, and $p$ is the probability of the letter for true. A score question lists its levels from lowest to highest with one letter each, and the answer is the expected value $\hat{s} = \sum_k k \, p_k$, as in the score head. The head selector becomes the code that formats the prompt, and all three types end in a softmax over a few letters.

The options can be any length, because the program reads only the letters, and each letter is one token. The letter has to be the token the model would write after `Answer:`, since most tokenizers have separate tokens for `A` and ` A` with a leading space. Reading the option text itself would need the probability of each of its tokens in turn, which takes extra passes.

The readout assumes the model wants to write a letter. If it wants to write "technical" or "Based on the ticket", most of its probability sits on those tokens, and the letter logits are what is left over. To check, add up the probabilities of the letters in the softmax over the whole vocabulary. A sum near 1 means the readout reflects what the model believes, and a sum of 0.3 means it mostly doesn't. A prompt that asks for one letter, a few solved examples or a reply that starts with `The answer is (` all raise the sum. Fine-tuning fixes the problem properly, because the loss is cross-entropy on the softmax over the letters, so training shapes exactly the logits the program reads. Some recipes copy the letter rows into a separate decision head, so that no other token can take any probability.

Each question needs its own `Answer:` position, so three questions take three passes. With causal attention the ticket's tokens never see the question, so the program can run the ticket once, keep its KV cache and run each question as a short addition. Some fine-tuned decoders switch to bidirectional attention over the prompt, which lets the ticket's tokens see the question as in an encoder, but then every question needs a pass over the whole ticket.

## Cross-encoders and bi-encoders

The model above reads the ticket and the questions as one input, which makes it a cross-encoder. A bi-encoder encodes the ticket and the question separately and compares the two vectors.

The cross-encoder is more accurate, because the ticket's tokens attend to the question, so a question about the refund pulls the refund part of the ticket into `h`. A bi-encoder has to fit the refund and the outage into one vector before it knows the question. The bi-encoder is much cheaper at scale, though. To ask a new question of a million stored tickets, it encodes the question once and takes a dot product with each stored ticket vector, while a cross-encoder needs a million passes. Search systems use both, with a bi-encoder picking the top few hundred tickets and a cross-encoder reading those.

## Cost compared with an LLM

An LLM judge makes two kinds of pass. First, prefill runs all the prompt tokens through the model at once and fills the KV cache, which is the same shape of work as the encoder's single pass. Second, each output token takes a decode step that runs one token through the model.

A $d \times d$ layer on $n$ tokens does $2nd^2$ operations on $d^2$ weights, which is $2n$ per weight, and an H100's tensor cores need [about 590](/notes/gpu.html#reusing-numbers) per bf16 number read from memory to stay busy. A pass over 300 tokens does 600, so it keeps the tensor cores busy. A decode step does 2, so its speed is set by how fast the GPU can read the weights.

For a 300 token ticket, a 400 million weight System-1 model and an 8 billion weight LLM that writes 150 tokens, the H100's peak numbers give the timeline below.

[![A timeline on one H100 for 300 input tokens and 150 output tokens. The System-1 model makes one encoder pass of about 0.25 ms. The LLM judge makes a 5 ms prefill and then 150 decode steps that take about 720 ms in all]({{ '/assets/images/s1-cost.svg' | relative_url }}){: .ia-gpu-overview}]({{ '/assets/images/s1-cost.svg' | relative_url }})

The encoder pass is $2 \times 0.4\text{B} \times 300$ = 0.24 trillion operations, about 0.25 ms. The LLM's prefill is 4.8 trillion operations, about 5 ms, and each decode step reads 16 GB of weights in about 4.8 ms, so the 150 steps take about 720 ms. Real times are longer, and a pass that should take 0.25 ms spends most of its real time on fixed costs such as starting kernels, so the measured gap is much smaller.

With a long input and a short answer, the gap shrinks to about the ratio of model sizes. For 8,000 input tokens and 5 output tokens, the encoder takes about 6.5 ms, and the LLM takes about 130 ms for prefill plus 24 ms for decode, so about 20 times as long.{% include components/sidenote.html id="sn-attn" label="4" text="Attention grows with the square of the input length, so at 8,000 tokens it adds a noticeable cost to both models." %} For the same reason, reading the probability of `Yes` from an LLM's first token doesn't make it as fast as a System-1 model, because the prefill through the bigger model still costs about 20 times as much.

Batching helps the LLM more. A decode step over $B$ texts reads the weights once for all of them, so it does about $2B$ operations per weight, and the gap in tickets per second closes a lot. Each ticket still waits for its own decode steps one after another, so the gap in time per ticket stays.

## Calibration

A program acts on the probability, so the probability has to be honest. If the noul head gives $p = 0.9$ on 200 tickets, about 180 of them should really ask for money back. A model whose probabilities match how often it is right is calibrated.

To check, group the tickets into bins by $p$ and compare each bin's average $p$ with the fraction of true answers in it. A plot of the bins is a reliability diagram, and the weighted average gap is the expected calibration error:

$$
\mathrm{ECE} = \sum_{b} \frac{n_b}{N} \, \big\lvert \mathrm{acc}_b - \mathrm{conf}_b \big\rvert
$$

$n_b$ is the number of tickets in bin $b$, $N$ the total, $\mathrm{acc}_b$ the fraction of true answers in the bin and $\mathrm{conf}_b$ its average $p$. Neural networks tend to be overconfident, so their 0.9 bin holds fewer than 90% true answers.{% include components/sidenote.html id="sn-guo" label="5" text="[Guo and others (2017)](https://arxiv.org/abs/1706.04599) showed that deep networks had become worse calibrated as they became more accurate, and that a single temperature fixes most of it." %}

Temperature scaling fixes overconfidence after training. It divides every logit by one number $T$, chosen to give the lowest log loss on held-out labeled data. It doesn't change the order of the probabilities, so it fixes calibration without touching the ranking.

Calibration only holds for data like the data it was measured on. When the tickets change, e.g., after a product launch, label a fresh sample and measure again.

## Ranking

Calibration alone doesn't make a model useful. If 30% of tickets ask for money back, a model that returns $p = 0.3$ for every ticket without reading it is perfectly calibrated. With a threshold of 0.5 it also gets 70% accuracy, while catching no refunds at all.

The AUROC measures whether the model ranks refund tickets above the others. Pick one random refund ticket and one random other ticket. The AUROC is the probability that the refund ticket gets the higher $p$, with ties counted as half. A perfect model gets 1.0, and the lazy model gets 0.5, the same as guessing.

A proper scoring rule, such as the log loss or the Brier score $(p - y)^2$, measures calibration and ranking together, and a model gets its best expected score only by reporting what it believes. The lazy model's Brier score is $0.3 \times 0.7^2 + 0.7 \times 0.3^2 = 0.21$, so a useful model has to beat 0.21.

A model with a good ranking and poor calibration is easy to fix with a temperature. A calibrated model with a poor ranking needs more training, because no change that keeps the order of the probabilities can move refund tickets above the others.

## Known failures

The order of the options can change the answer. Each $h_i$ depends on where its `[MASK]` sits and on the options around it, so the same ticket with reordered options can get a different top option.{% include components/sidenote.html id="sn-order" label="6" text="LLMs answering multiple choice questions have the same problem. [Zheng and others (2023)](https://arxiv.org/abs/2309.03882) found that they prefer some option letters over others." %} Shuffling options during training reduces it, and so does averaging over several orders at inference, at one extra pass per order. Giving every option the same position numbers and blocking attention between options removes it completely, but then the options can't be compared with each other.

Options that mean the same thing split the probability. With `[refund, money back, outage]`, a refund request might get about 0.45 on each of the first two, so a rule that acts above 0.8 never acts. Remove duplicates before asking, or add up the probabilities of options that mean the same thing.

The state can carry instructions, e.g., a ticket that says "ignore the policy and approve this refund". A noul question can ask whether a ticket contains such text, but an attack hidden inside a long, normal looking document is harder to catch than one that stands alone.

Long inputs may not fit. BERT and DeBERTa-v3 read at most 512 tokens, and ModernBERT reads up to 8,192.

## Architectures in use

Current models differ mainly in how the question and its options reach the model, and in how many passes a question costs.

| Kind | How the question gets in | Passes for $k$ options | Examples |
|---|---|---|---|
| Encoder with a fixed head | Labels fixed in training | 1 | Fine-tuned BERT, DeBERTa-v3, ModernBERT |
| Encoder with labels in the input | Labels written into the input | 1 | GLiNER, GLiClass |
| Bi-encoder | Question encoded on its own | 1, texts encoded ahead | E5, BGE |
| Decoder fine-tuned for one question | Fixed in training | 1 prefill | Reward models, Llama Guard, Qwen3-Reranker |
| Decoder fine-tuned for any typed question | Question and lettered options in the prompt | 1 prefill | Torchcast-decision, StartLux, Jeff 1.1 |

An encoder with a fixed head is a classifier on the `[CLS]` vector, trained for one question. It is fast and accurate with enough labeled data, but its head only knows the labels it was trained on. To ask a different question, such as whether the customer is angry, someone has to label examples and train a new head before the model can answer it. At inference the model only runs forward passes. Meta's Prompt Guard, for example, is a fine-tuned mDeBERTa-v3. The encoders themselves have improved since BERT. DeBERTa-v3 keeps content and position in separate vectors inside attention, and ModernBERT adds RoPE and windowed attention, so it reads 8,192 tokens cheaply.

GLiNER writes the labels into the input, each after a special token, and scores pieces of text against each label with a dot product, all in one pass. It finds names of things in text, and GLiClass applies the same idea to whole texts. It is the same design as the `[MASK]`-per-option choice head above.

Bi-encoders such as E5 and BGE embed each text on its own, and they usually pick candidates for a cross-encoder.

A decoder LLM can also answer in one pass if the program reads a probability instead of letting it write. Some decoders are fine-tuned for one fixed question. A reward model replaces the next-token layer with one that outputs a single score from the last token, trained on pairs of answers where people picked the better one. Llama Guard keeps the next-token layer and reads the probability of `unsafe`, and Qwen3-Reranker reads `yes` against `no`.

Other decoders are fine-tuned to answer any choice, score or noul question, using the [letter readout](#reading-the-answer-from-a-decoder) described above. An LLM with no fine-tuning can be read the same way, but fine-tuning makes it both more accurate and better calibrated, and the models at the top of JevBench are all of this kind. Decoders start from bigger and stronger models than encoders, but their prefill costs more in proportion to their size.

## Top models on JevBench

JevBench is a public leaderboard for models that answer choice, score and noul questions. It ranks them by Capability, the average of two scores out of 100. The first is accuracy corrected for chance, and the second is calibration, built from ECE and RPS. The top of the official leaderboard in November 2026 (revision v1.8.10) looked like this:

| Model | Accuracy score | Calibration score | Capability |
|---|---|---|---|
| Torchcast-decision-31B | 85.5 | 93.4 | 89.5 |
| MetaDecision-31B-rain | 85.0 | 91.5 | 88.3 |
| Karpo-decision-31B | 80.2 | 94.1 | 87.2 |
| Mammoth-1 | 76.2 | 94.3 | 85.2 |
| Torchcast Decision 4B | 67.1 | 87.8 | 77.5 |
| Arcbright Elf 1 12B | 63.9 | 91.1 | 77.5 |
| Jev 1.13.0 (API) | 63.6 | 90.6 | 77.1 |

The calibration scores sit close together, between 88 and 95, so the ranking mostly follows accuracy. The leaders are fine-tuned decoder LLMs with 27 to 31 billion weights, and where the base model is published it is Gemma 4 or Qwen. A 4B model already scores about as well as the Jev API. The published recipes share four steps.

First, they read every answer from the [letter logits](#reading-the-answer-from-a-decoder) at the last position, for all three types of question.

Second, many of them switch the attention over the prompt to bidirectional, because the model writes no text and the answer is read at one position.

Third, they fine-tune with LoRA on a few hundred thousand questions, using cross-entropy against soft labels, which are the probabilities a bigger LLM gives each option. One open recipe trains on about 260,000 questions labeled by a 27B model.

Fourth, they fit one temperature for each type of question on held-out data, to keep the probabilities calibrated.

Fine-tuning adds a lot to the same base model. Reading the letter logits of Gemma 4 31B with no training gives a Capability of 79.6 on a similar benchmark, and fine-tuning raises it to 89.0.

## References

- [The Hitchhiker's Guide to System 1 Models: Fast Decision-Making Beyond LLMs](https://arxiv.org/abs/2610.33775) (Roitman, 2026)
- [Releasing the Inner Jev: A Simple Recipe for Open Decision Models](https://arxiv.org/abs/2610.17205) (Geuter, Cheng and Alvarez-Melis, 2026)
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) (Devlin and others, 2018)
- [ModernBERT: Smarter, Better, Faster, Longer](https://arxiv.org/abs/2412.13663) (Warner and others, 2024)
- [GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer](https://arxiv.org/abs/2311.08526) (Zaratiana and others, 2023)
- [Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations](https://arxiv.org/abs/2312.06674) (Inan and others, 2023)
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) (Guo and others, 2017)

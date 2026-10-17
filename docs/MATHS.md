# The maths behind CallAI OTR

Every number here was measured on real UPESSC OTR helpline calls (the data itself is not in this repository).
"Gemini" means the labels and transcripts the portal's Gemini integration produced; it is the reference we imitate.

1. [Audio and speech segments](#1-audio-and-speech-segments)
2. [Transcription (Whisper) and WER](#2-transcription-whisper-and-wer)
3. [Who is speaking: AGENT vs CANDIDATE](#3-who-is-speaking-agent-vs-candidate)
4. [Category and sub-category](#4-category-and-sub-category)
5. [Agent Score, Call Resolved, Language, Audio Rating](#5-agent-score-call-resolved-language-audio-rating)
6. [Accuracy vs Gemini: all benchmarks](#6-accuracy-vs-gemini-all-benchmarks)
7. [Cost](#7-cost)
8. [Text-to-speech (the voice bot)](#8-text-to-speech-the-voice-bot)
9. [Worked example: the sample call](#9-worked-example-the-sample-call)

---

## 1. Audio and speech segments

Recordings arrive as 8 kHz mono telephone audio. Whisper expects 16 kHz, so the signal is upsampled by a
polyphase filter (`resample_poly(x, 2, 1)`: insert one zero between samples, low-pass, scale).

For voice-activity detection only, a copy is RMS-normalised so loud and quiet calls look alike:

$$x' = x \cdot \frac{0.06}{\mathrm{RMS}(x)}, \qquad \mathrm{RMS}(x)=\sqrt{\tfrac1N\textstyle\sum_n x_n^2}$$

Silero VAD gives speech probabilities per 32 ms frame; contiguous speech becomes a segment, padded by 150 ms and
capped at 25 s (Whisper's window is 30 s). One segment is roughly one speaker turn, which is what makes the
speaker step possible.

## 2. Transcription (Whisper) and WER

**Model.** Whisper large-v3-turbo (809 M parameters), fine-tuned so that it writes what Gemini writes
(romanised Hinglish). Trained: the decoder and the top 4 encoder layers (251 M parameters); the rest frozen.
Data: **4,183 calls, 111 hours**, cut into 25,337 windows paired with Gemini's text. Loss: token cross-entropy

$$\mathcal{L} = -\frac1T\sum_{t=1}^{T}\log p_\theta(y_t \mid y_{<t}, \text{audio})$$

with AdamW, learning rate 1e-5, 2 epochs, SpecAugment and speed perturbation, fp16 on one T4 (207 min).

**Loop collapse.** Whisper sometimes repeats a phrase forever on silence or noise. Any n-gram (n ≤ 4) repeated
more than twice in a row is cut back to two copies. This alone moves WER from 28.0% to 24.1%.

**Word error rate.** Align our words to Gemini's (minimum edit distance) and count substitutions S, deletions D,
insertions I against the N reference words:

$$\mathrm{WER} = \frac{S + D + I}{N}$$

| on 300 held-out calls (never trained on) | WER | substituted | missed | extra |
|---|---:|---:|---:|---:|
| previous system (Qwen3-ASR + romaniser) | 37.0% | 20.2% | 10.4% | 5.3% |
| fine-tuned Whisper | 28.0% | 13.5% | 5.8% | 6.9% |
| **fine-tuned Whisper + loop collapse (shipped)** | **24.1%** | 12.8% | 6.5% | 4.0% |
| round-2 fine-tune (short run, 1,982 steps) | 25.0% | 13.0% | 5.2% | 6.1% |

Round 2 was *not* adopted: it got closer on missed words but added more extra words. Most remaining differences
are spellings of romanised Hindi (kijiye / kijie), which Gemini itself writes inconsistently.

**Faithfulness check.** Matching Gemini is only good if we still match the audio. An independent ASR
(whisper-hindi-large-v2) heard 2,472 words on 27 held-out calls: Gemini recalls 76.1% of them, our model 76.9%.
So the fine-tune got closer to Gemini without inventing words.

## 3. Who is speaking: AGENT vs CANDIDATE

The recording is one mixed channel, so roles are inferred per segment (`callai/turns2.py`).

**Text evidence.** For segment *i*: its words and word pairs, its first and last word, the words of the
segments before and after, its position in the call, its length and the pause before it. A logistic regression
gives

$$\ell^{\text{text}}_i(r) = \log P(r \mid \text{words}_i), \qquad r \in \{\text{AGENT},\ \text{CANDIDATE},\ \text{SYSTEM}\}$$

**Voice evidence.** The agent speaks into a headset, the candidate through a mobile phone, so they sound
different. Each segment gets 42 voice numbers: 20 MFCC means, 20 MFCC standard deviations, log energy and the
spectral centroid. They are z-scored **within the call**, so only differences between the two people matter:

$$z_i = \frac{f_i - \mu_{\text{call}}}{\sigma_{\text{call}}}$$

From these: the distance to the previous and next segment (a jump means the speaker changed), a 2-cluster
k-means of the call's segments (two people), and for each cluster the average text log-odds of its segments,
$\bar\ell(\text{CANDIDATE}) - \bar\ell(\text{AGENT})$, which names the cluster.

**Decision.** A gradient-boosted tree model combines all of it into $P(r \mid \text{segment}_i)$; then the
Viterbi algorithm picks the most likely sequence of roles, using learned role-to-role transition probabilities
$T(r' \to r)$:

$$\hat r_{1..n} = \arg\max_{r_{1..n}} \sum_i \big[\log P(r_i \mid \text{seg}_i) + \log T(r_{i-1} \to r_i)\big]$$

Trained on 2,000 calls, tested on 300: **80.6%** of words get the same speaker as Gemini (words only: 73.9%).
The ceiling is 88.1%: 12% of words sit in segments where both people talk and a segment can only have one role.

## 4. Category and sub-category

The portal's Gemini picks one of 196 sub-categories from their *names alone* (its prompt contains the name list,
no definitions). So the best way to answer like Gemini is to learn from Gemini's own decisions: about 7,200
calls it labelled. Three base models each score every sub-category (`callai/gemini_cls.py`):

**(a) Text SVM.** TF-IDF on word 1-2 grams (50,000) and character 2-5 grams (50,000):

$$\text{tfidf}(t,d) = \big(1+\log \text{tf}_{t,d}\big)\cdot\Big(\log\frac{1+n}{1+\text{df}_t}+1\Big)$$

then a one-vs-rest linear SVM (hinge loss, C = 0.5). Each call contributes twice: our transcript and Gemini's.
Character n-grams absorb spelling variants (shikayat / shikaayat).

**(b) Embedding classifier.** bge-m3 turns a transcript into a unit vector $e \in \mathbb R^{1024}$; a
multinomial logistic regression gives $P(c\mid e) = \mathrm{softmax}(We+b)_c$.

**(c) Nearest calls.** The 15 most similar labelled calls by cosine similarity $s_j = e\cdot e_j$ vote, each with
weight $\max(s_j,0)^3$ (close neighbours count much more).

**Re-ranker ("decision tree").** Candidates = the union of each model's top 5 (Gemini's label is among them for
87% of calls). For every candidate: each model's score, rank, gap to its best, its category's best score, and the
label's prior frequency. A gradient-boosted tree model (300 rounds max, early stopping) learned on 5-fold
out-of-fold scores estimates $P(\text{this is Gemini's label})$; the top candidate wins. The category follows
from the sub-category.

**Confidence** = the winner's re-ranker probability divided by the sum over candidates. Calls under 0.4 get
`needs_review`.

| 631 later calls, held out | sub-category = Gemini | category = Gemini |
|---|---:|---:|
| previous LLM categoriser (Qwen3-4B + retrieved examples) | 35.3% | 75.9% |
| text SVM alone | 51.3% | 77.7% |
| embedding LR alone | 47.2% | 75.9% |
| nearest calls alone | 46.6% | 76.4% |
| **re-ranked stack (shipped)** | **53.2%** | **79.1%** |
| stack, only calls with confidence ≥ 0.5 (64% of calls) | 66.1% | |

Tried and rejected: letting the LLM re-choose among the top 5 (45.5%: it does not think like Gemini), weighting
recent calls more (lower), wider candidate lists (no gain).

**More data still helps** (text SVM alone, same test calls):

| training calls | 1,650 | 3,300 | 4,950 | 6,600 |
|---|---:|---:|---:|---:|
| sub-category = Gemini | 46.0% | 47.5% | 48.8% | 51.0% |

Doubling the labelled calls should add roughly 3-4 points.

## 5. Agent Score, Call Resolved, Language, Audio Rating

**Agent Score.** Qwen3-4B rates the agent 0-2 on five items: greeting, understanding, correctness against the
approved answer for that sub-category, next steps, closing. Gemini's 1-10 scores are almost always 7 or 8 and
drop mainly when the call was not resolved:

| Gemini's Call Resolved | No | Partial | Yes |
|---|---:|---:|---:|
| Gemini's mean Agent Score | 5.3 | 5.9 | 7.4 |

So our signals $x$ (5 items, their sum, resolved, audio rating, $\log(1+\text{words})$, $\log(1+\text{seconds})$,
all z-scored) feed a multinomial logistic regression over Gemini's scores $k \in \{5,\dots,9\}$, and we report
the expected score

$$\text{Agent Score} = \mathrm{round}\Big(\sum_k k\,P(k\mid x)\Big)$$

On 629 calls (5-fold cross-validated): same score as Gemini 49%, within one point 91% (always saying 7: 46% / 88%;
our raw item sum: 12% / 39%).

**Language.** A word classifier fitted on Gemini's labels (Hindi / Hinglish / "Hindi, English"): 68% agreement;
the LLM keeps the decision only when it hears English.

**Audio Rating.** A rule on words per minute of speech $w = \frac{\text{words}}{\text{speech seconds}/60}$ and the
share of speech segments that produced no text $e$:
Poor if words < 20, $w < 60$ or $e \ge 0.3$; Good if $w \ge 100$ and $e \le 0.1$; otherwise Moderate.

## 6. Accuracy vs Gemini: all benchmarks

| part | trained on | tested on (held out) | result |
|---|---:|---:|---|
| transcription | 4,183 calls (111 h) | 300 calls | 24.1% words differ |
| speaker roles | 2,000 calls | 300 calls | 80.6% of words same speaker |
| category / sub-category | 6,576 calls (final model 7,201) | 631 later calls | 79.1% / 53.2% |
| Agent Score | 629 calls | 5-fold cross-validation | 49% exact, 91% within 1 |
| Call Resolved | (LLM, no training) | 631 calls | 82% same as Gemini |
| Language | 628 calls | same 628 | 68% |

## 7. Cost

**Throughput, measured** on one NVIDIA T4 (16 GB, the GPU in AWS g4dn.xlarge): 631 calls averaging 2.3 minutes
took 107 minutes end to end (download, transcription, roles, categories, LLM scoring).

$$\text{throughput} = \frac{631}{107\ \text{min}} = 5.9\ \text{calls/min} \approx 354\ \text{calls/hour}$$

**Cost per call** at the on-demand g4dn.xlarge list price (about \$0.53/h, US region; check current AWS pricing,
Mumbai is a little higher) and ₹88 per \$ (assumption):

$$\frac{\$0.53}{354\ \text{calls}} = \$0.0015 \approx ₹0.13\ \text{per call} \approx ₹0.057\ \text{per call-minute}$$

**A month of 27,000 calls:**

$$\frac{27{,}000}{354} \approx 76\ \text{GPU-hours}$$

| how it runs | GPU hours/month | g4dn.xlarge |
|---|---:|---:|
| batches, scaled to zero between them | ~90 (76 + start-ups) | ~\$50 ≈ ₹4,400 |
| same on spot instances (can be interrupted) | ~90 | ~\$18 ≈ ₹1,600 |
| one machine during working hours (10 h × 30 days) | 300 | ~\$160 ≈ ₹14,000 |
| one machine 24×7 | 730 | ~\$385 ≈ ₹34,000 |

Plus ~\$5/month of disk. One T4 handles a day's 900 calls in about 2.5 hours.

## 8. Text-to-speech (the voice bot)

The voice bot answers callers with **Piper hi_IN-pratham-medium**, a VITS model (text → phonemes → waveform in
one network) that runs on the CPU: about 1 minute of speech in 1.5 seconds, i.e. ~40× faster than real time, so
no GPU and no per-call cost.

* Replies are written in romanised Hinglish; a Hindi voice needs Devanagari. Conversion is **word by word from a
  fixed dictionary** (`callai/devanagari.py`, `products/otr/kb_devanagari_lexicon.json`). An LLM was tried and
  rejected because it changed facts ("pati paksh" became "pita paksh"). Words not in the dictionary are read
  with English pronunciation in the same sentence, so one voice covers Hindi, Hinglish and English.
* Portal names are spoken in full: "UPESSC" → "Uttar Pradesh Shiksha Seva Chayan Aayog", "OTR" → "One Time
  Registration".
* The 317 approved knowledge-base replies are pre-rendered once (131 minutes of audio), so most replies cost
  nothing at call time; Pratham speaks live only for anything new.
* Synthesis settings: length scale 1.05 (slightly slower), noise 0.75, phoneme-duration noise 0.9 (less flat).

**The sample call** (`sample/`) is made with the same voice. The candidate is the same voice played 1.19× faster
(a pitch rise of $12\log_2 1.19 \approx 3$ semitones) and band-limited to 300-3400 Hz like a phone line, then the
whole call is mixed down to 8 kHz mono like the IVR.

## 9. Worked example: the sample call

`sample/sample_call.wav` is synthetic (no real caller), 63 s, 9 turns
(script: `sample/sample_call_script.txt`). The package produced (`sample/sample_output.json`):

* **11 speech segments**; transcript in `sample/sample_transcript.txt`.
* **Speaker roles:** 9 of 10 transcript lines correct. The agent's greeting was split into two segments and the
  first half was labelled CANDIDATE.
* **Category / sub-category:** Registration & Portal / **Mobile OTP Not Received** (the intended label),
  confidence 0.78; runners-up "Portal Not Loading / Technical Error", "OTP Login Not Working".
* **QA:** greeting 2, understanding 2, correctness 1, next steps 1, closing 2 → raw 8 → Agent Score 8;
  Language Hindi; Audio Rating Good.
* **Transcription errors** come from the synthetic voice: "karoon" → "cocoon", "resend" → "ghazan".
* Time on a busy laptop CPU: 620 s to transcribe (seconds on a GPU), 22 s for categories + QA.

# LLM Context Drift and Hallucination Detection

## Overview

This project investigates how Large Language Models (LLMs) become susceptible to hallucinations when exposed to progressively changing contextual information. Using **TinyLlama-1.1B-Chat**, the project analyzes changes in hidden representations, attention distributions, and semantic consistency to detect context drift before hallucinations become apparent in the generated response.

The framework combines internal model analysis with semantic evaluation, providing insight into how an LLM's reasoning evolves as additional relevant and irrelevant information is introduced.

---

## Features

- Context titration experiments using progressive prompt injection
- Hidden representation drift analysis
- Attention distribution analysis
- Semantic hallucination detection
- Multi-metric drift evaluation
- Automatic hallucination classification
- Visualization of internal model behaviour
- Comparative evaluation of relevant vs irrelevant context

---

## Methodology

The project evaluates the effect of injected context on model behaviour through two experimental tracks:

### Relevant Context

Additional context supports the original question and should improve factual consistency.

### Irrelevant Context

Unrelated context is progressively injected to observe whether the model experiences context drift and begins generating hallucinated information.

Each round measures changes in the model's internal state before generating a response.

---

## Drift Metrics

Several internal metrics are computed to monitor changes inside the transformer.

### Representation Drift

Measures cosine distance between hidden-state representations across rounds.

### Jensen-Shannon (JS) Drift

Measures changes in attention distributions between successive prompts.

### Spearman Rank Correlation

Evaluates whether the model shifts its attention priorities.

### Attention Entropy

Measures how focused or dispersed the attention mechanism becomes.

---

## Hallucination Detection

Generated responses are evaluated using multiple perspectives:

- Semantic similarity with a reference answer
- Named Entity consistency
- Numerical consistency
- Contradiction detection
- Overall semantic deviation

Sentence embeddings generated using **SentenceTransformers** are compared against verified reference answers to identify hallucinations.

---

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- TinyLlama-1.1B-Chat
- SentenceTransformers
- spaCy
- NumPy
- Matplotlib

---

## Workflow

1. Load TinyLlama model.
2. Generate a baseline response.
3. Inject contextual information incrementally.
4. Record hidden states and attention maps.
5. Compute internal drift metrics.
6. Generate responses after each injection.
7. Detect hallucinations using semantic evaluation.
8. Compare relevant and irrelevant context experiments.
9. Visualize drift trends across all rounds.

---

## Results

The project provides:

- Internal representation drift measurements
- Attention drift analysis
- Semantic similarity scores
- Hallucination detection reports
- Comparative plots for relevant and irrelevant context
- Early indicators of context degradation

---

## Installation

Install the required packages:

```bash
pip install transformers torch sentence-transformers spacy matplotlib numpy
```

Download the spaCy language model:

```bash
python -m spacy download en_core_web_sm
```

---

## Usage

Run the notebook:

```bash
jupyter notebook NLPProject_Complete.ipynb
```

Execute all cells to reproduce the experiments and generate evaluation plots.

---

## Future Improvements

- Evaluate larger LLMs such as Llama 3 and Mistral
- Extend to multi-turn conversations
- Fine-tune thresholds for different model sizes
- Develop real-time context drift monitoring
- Integrate retrieval-augmented generation (RAG)
- Build a live hallucination warning system

---

## Applications

- AI Safety
- Hallucination Detection
- Trustworthy AI
- Conversational AI
- LLM Evaluation
- Prompt Engineering Research
- Context Monitoring Systems

---

## License

This project is intended for educational and research purposes.

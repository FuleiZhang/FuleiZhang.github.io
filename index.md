---
layout: home
title: "Fulei Zhang"
tagline: "AI Researcher · Post-Training, Reward Modeling & Conversational AI"
---
<p class="contact" markdown="1">[Email](mailto:zhang.fulei@columbia.edu)</p>

## 👋 Hello!

I’m Fulei Zhang, an AI Researcher at CHAI AI. My research focuses on large language models (LLMs), especially post-training, and spans training, inference, and large-scale experimentation. Previously, I was an Applied Scientist at Amazon.

---

## 🔎 Research focus

I work on reward models and post-training systems for capable, reliable language models, and study the empirical and systems questions behind training them:

- **Reward modeling:** discovering useful reward signals and translating them into preference-learning, scalar-regression, and multilabel prediction tasks.
- **Post-training & RL:** reward systems for GRPO, supervised fine-tuning, and post-training recipes for open-source foundation models.
- **Evaluation & reliability:** designing measurable training signals, diagnosing failure modes, and connecting offline evaluation to user and business outcomes.
- **Scalable training:** reproducible experimentation across models, data, and multi-node training and inference infrastructure.

---

## ✍️ Writing

Notes from fine-tuning MoE models

{% include post-list.html posts=site.posts %}

[All articles]({{ '/writing/' | relative_url }})

---

## 🧭 Experience

**CHAI AI · AI Researcher** · Apr 2026 – Now

Research in reward modeling, including reward-signal discovery and design; preference BT reward model, regression, and multilabel reward-model training; and reward signal ensemble methods, and model mergeing. Trained a reward model used in GRPO that improved a user engagement metric by 20%+ deployed in production.

Work on post-training latest open-source models including GLM, Gemma, and DeepSeek, using Transformers, Megatron-SWIFT, and vLLM across NVIDIA B200 and AMD MI325X GPU systems. Fast iteration, 

**Amazon · Applied Scientist** · Feb 2020 – Mar 2026

Worked on Customer Service AI team, developing conversational chatbot for Amazon Retail Customer Service. Led the design and deployment of LLM agents for Amazon customer service: an agent that follows customer-service policies and workflows, selects tools, and composes replies, and the real-time safety and compliance layer that checks its responses. The work spanned synthetic data, SFT and RL training, and guardrail models.

---

## 📄 Publications

[**PersonaChatBench: Evaluating Chat Assistants with Diverse Simulated Users**](https://arxiv.org/pdf/2610.42060)

Zheyuan Deng, Taoran Li, Jingwen Zhang, Yuante Li, Dachuan Zhao, Fulei Zhang, et al. · *arXiv preprint, October 2026*

Introduces a benchmark that pairs each task with several simulated users, each driven by a private persona card of needs, preferences and interaction behaviors. Evaluating 20 language models across six domains shows that strong task performance does not necessarily mean a user's individual needs are met.

[**Stylistic Shifts in Human–LLM Conversations: Challenges and Adaptation**](https://openreview.net/pdf/323aa5d2533829f0dfcf0651461ff78eaa9edd83.pdf)

Fulei Zhang, Zhou Yu · *NeurIPS 2025 Workshop on Reliable ML from Unreliable Data*

Analyzes how user language differs between human–LLM and human–human interactions, then evaluates style-aware post-training data augmentation against inference-time reformulation. Stylistically diverse training data improves intent detection on real human–LLM messages.

---

## 🎓 Education

**Columbia University** · M.S. in Operations Research, School of Engineering and Applied Science

**Tsinghua University** · M.S in Management Science and Engineering, School of Economics and Management

**China University of Political Science and Law** · B.A. in Economics; B.S. in Mathematics and Applied Mathematics

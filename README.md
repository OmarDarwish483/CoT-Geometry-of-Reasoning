# 🧠 The Geometry of Reasoning: Visualizing Chain-of-Thought in Embedding Space

**Uncover how "thinking step-by-step" reshapes a language model's hidden representations through geometric analysis of reasoning trajectories.**

When you prompt a model to *"think step by step"*, something profound happens beneath the surface. This notebook dissects the **geometric fingerprint** of Chain-of-Thought (CoT) reasoning by analyzing GPT-2's hidden states across layers and tokens. Through dimensionality reduction, linear probing, and curvature analysis, we reveal how CoT forces the model through distinct regions of activation space—where intermediate concepts become explicitly represented, and pivot words act as inflection points in the reasoning path.

---

## 📖 Overview

### **Goal**
This notebook explores the **geometric differences** between direct-answer and Chain-of-Thought (CoT) reasoning in language models. By projecting hidden states into 2D/3D space, training linear probes, and detecting pivot words, we answer:
- How does CoT alter the *trajectory* of hidden representations?
- When does the model "know" the answer during reasoning?
- Which tokens act as geometric pivots in the reasoning path?

### **Problem Solved**
Traditional CoT analysis focuses on *outputs* (e.g., accuracy gains). Here, we shift the lens to **internal representations**, asking:
> *"What does thinking look like in embedding space?"*

We test this on **arithmetic, logic, and commonsense problems**, comparing:
- **Direct prompts**: Short, answer-only responses (e.g., *"Q: 5 + 3? A: 8"*).
- **CoT prompts**: Step-by-step reasoning (e.g., *"Q: 5 + 3? A: First, I have 5. Then I add 3. So 5 + 3 = 8"*).

### **Approach**
1. **Extract hidden states** from GPT-2 for both prompt types.
2. **Visualize trajectories** using PCA/t-SNE to compare CoT vs. direct paths.
3. **Probe representations** with linear classifiers to measure when the answer becomes "readable."
4. **Detect pivot words** by analyzing curvature in hidden-space trajectories.
5. **Quantify anisotropy** and spread to assess representation quality.

---

## 🗂️ Notebook Structure

| Section | Title | Description |
|--------|-------|-------------|
| 1 | **Setup and Imports** | Load libraries (Transformers, PyTorch, scikit-learn) and configure GPT-2. |
| 2 | **Theory: What Does CoT Change?** | Introduce the geometric hypothesis: CoT forces trajectories through regions where intermediate concepts are explicitly represented. |
| 3 | **Problem Set** | Define 8 problems (arithmetic, logic, commonsense) with direct/CoT variants. |
| 4 | **Extracting Hidden States** | Use hooks to capture hidden states for all layers/tokens. |
| 5 | **Per-Token Hidden State Heatmap** | Visualize L2 norms of hidden states to identify high-activation tokens. |
| 6 | **PCA Trajectory: CoT vs Direct** | Project last-layer hidden states into 2D to compare reasoning paths. |
| 7 | **3D PCA Trajectory Animation** | Extend PCA to 3D for richer geometric insights. |
| 8 | **t-SNE: Clustering Reasoning Styles** | Use t-SNE to cluster trajectories by problem type. |
| 9 | **Layer-by-Layer Representation Evolution** | Track how hidden states evolve across layers. |
| 10 | **Linear Probes: When Does the Model "Know"?** | Train classifiers to detect when the answer becomes decodable. |
| 11 | **Pivot Word Detection** | Identify tokens (e.g., *"therefore"*) where trajectories sharply turn. |
| 12 | **Reasoning Pivot Analysis** | Quantify curvature to measure geometric inflection points. |
| 13 | **Cosine Similarity: Trajectory Alignment** | Compare CoT vs. direct paths using cosine similarity. |
| 14 | **Representation Quality** | Measure anisotropy and spread to assess embedding quality. |
| 15 | **Cross-Problem Trajectory Comparison** | Aggregate trajectories across all problems. |
| 16 | **LinkedIn Post Kit** | Pre-written insights for sharing results. |

---

## 🔬 Key Techniques & Libraries

### **Libraries**
| Library | Purpose |
|---------|---------|
| `transformers` | Load GPT-2 and extract hidden states. |
| `torch` | GPU-accelerated tensor operations. |
| `numpy` | Numerical computations (e.g., norms, PCA). |
| `scikit-learn` | PCA, t-SNE, logistic regression (probes). |
| `matplotlib`/`seaborn` | Visualizations (heatmaps, trajectories, 3D plots). |
| `mpl_toolkits` | 3D plotting. |

### **Methods**
| Technique | Description |
|-----------|-------------|
| **PCA** | Reduce 768D hidden states to 2D/3D for visualization. |
| **t-SNE** | Cluster trajectories by reasoning style. |
| **Linear Probes** | Train classifiers to predict answers from hidden states. |
| **Curvature Analysis** | Detect pivot words via sharp turns in trajectories. |
| **Anisotropy** | Measure directional variance in representations. |
| **Cosine Similarity** | Compare CoT vs. direct trajectory alignment. |

---

## 🚀 How to Run

### **Prerequisites**
- Python 3.8+
- Jupyter Notebook/Lab
- GPU (recommended for faster inference)

### **Step-by-Step**
1. **Clone the repository** (or download the notebook):
   ```bash
   git clone https://github.com/your-repo/CoT_Geometry_of_Reasoning.git
   cd CoT_Geometry_of_Reasoning
   ```

2. **Install dependencies**:
   ```bash
   pip install -q transformers torch matplotlib seaborn scikit-learn jupyter
   ```

3. **Launch Jupyter**:
   ```bash
   jupyter notebook CoT_Geometry_of_Reasoning.ipynb
   ```

4. **Run all cells** (Kernel → Restart & Run All).

### **Expected Output**
- Hidden state heatmaps (Section 5).
- 2D/3D PCA trajectories (Sections 6–7).
- t-SNE clusters (Section 8).
- Linear probe accuracy plots (Section 10).
- Pivot word detection (Section 11).

---

## 📊 Results / Insights

### **1. Hidden State Heatmaps**
CoT prompts exhibit **higher activation norms** across more tokens, especially in intermediate layers, suggesting deeper processing of reasoning steps.

![Hidden State Norm Heatmap for Arithmetic Problem](visualization_1.png)
*<p align="center"><i>Figure 1: Hidden state L2 norms for a direct (left) vs. CoT (right) arithmetic problem. CoT shows broader activation across tokens.</i></p>*

---

### **2. PCA Trajectories: CoT vs Direct**
CoT trajectories **cover more activation space** and follow distinct paths, while direct trajectories jump straight to the answer region.

![PCA Trajectory for Logic Problem](visualization_2.png)
*<p align="center"><i>Figure 2: PCA projection of last-layer hidden states for a logic problem. CoT (purple) explores more space than direct (red).</i></p>*

![PCA Trajectory for Arithmetic Problem](visualization_3.png)
*<p align="center"><i>Figure 3: Arithmetic problem trajectories. CoT paths (purple) are longer and more complex.</i></p>*

---

### **3. 3D PCA: The Shape of Thinking**
3D projections reveal **helical or spiral patterns** in CoT trajectories, hinting at iterative refinement of representations.

![3D PCA Trajectory](visualization_4.png)
*<p align="center"><i>Figure 4: 3D PCA of a CoT trajectory. The path spirals toward the answer, suggesting layered reasoning.</i></p>*

---

### **4. t-SNE Clustering**
t-SNE separates CoT and direct trajectories into **distinct clusters**, with CoT paths forming tighter groups by problem type.

![t-SNE Clustering of Trajectories](visualization_5.png)
*<p align="center"><i>Figure 5: t-SNE of all problems. CoT (purple) and direct (red) trajectories form separate clusters.</i></p>*

---

### **5. Linear Probes: When Does the Model "Know"?**
Probes achieve **higher accuracy earlier in CoT trajectories**, showing that intermediate steps make the answer decodable sooner.

![Linear Probe Accuracy by Layer](visualization_6.png)
*<p align="center"><i>Figure 6: Probe accuracy across layers. CoT (purple) reaches 90% accuracy earlier than direct (red).</i></p>*

---

### **6. Pivot Word Detection**
Tokens like *"therefore"* and *"so"* act as **geometric pivots**, where trajectories sharply turn toward the answer.

![Pivot Word Detection](visualization_7.png)
*<p align="center"><i>Figure 7: Curvature analysis identifies pivot words (gold) as inflection points in CoT trajectories.</i></p>*

---

### **7. Cosine Similarity: Trajectory Alignment**
CoT and direct trajectories **diverge early** but reconverge at the answer token, suggesting different paths to the same endpoint.

![Cosine Similarity Heatmap](visualization_8.png)
*<p align="center"><i>Figure 8: Cosine similarity between CoT and direct trajectories. Darker colors = higher divergence.</i></p>*

---

### **8. Representation Quality**
CoT representations are **more anisotropic** (directional), indicating structured reasoning paths.

![Anisotropy Comparison](visualization_9.png)
*<p align="center"><i>Figure 9: Anisotropy (variance ratio) for CoT vs. direct. CoT shows higher directional variance.</i></p>*

---

### **9. Cross-Problem Trajectories**
Aggregating all problems reveals **consistent geometric patterns** in CoT reasoning.

![Cross-Problem PCA](visualization_10.png)
*<p align="center"><i>Figure 10: PCA of all problems. CoT trajectories (purple) form a distinct "reasoning manifold."</i></p>*

---

### **10. Layer-by-Layer Evolution**
Hidden states evolve **non-linearly** across layers, with CoT showing more gradual transitions.

![Layer Evolution Heatmap](visualization_11.png)
*<p align="center"><i>Figure 11: Layer-wise hidden state evolution. CoT (right) shows smoother transitions.</i></p>*

---

### **11. Key Findings**
1. **CoT forces the model through a "reasoning manifold"**—a distinct region of activation space where intermediate concepts are explicitly represented.
2. **Pivot words act as geometric inflection points**, marking transitions between reasoning steps.
3. **Linear probes decode answers earlier in CoT**, confirming that intermediate steps make the answer accessible sooner.
4. **CoT trajectories are more anisotropic**, suggesting structured, directional reasoning paths.
5. **Direct trajectories are shorter but less interpretable**, jumping straight to the answer without intermediate representations.

---

## 💡 Possible Extensions

| Idea | Description |
|------|-------------|
| **Larger Models** | Repeat the analysis with Llama-2 or Mistral to see if geometric patterns scale. |
| **Multi-Hop Reasoning** | Test on problems requiring 3+ reasoning steps (e.g., "If A > B and B > C, is A > C?"). |
| **Adversarial Prompts** | Compare trajectories for correct vs. incorrect CoT (e.g., "1 + 1 = 3"). |
| **Dynamic Visualization** | Create interactive 3D plots (Plotly) to explore trajectories in real time. |
| **Probe Generalization** | Train probes on one problem type and test on another (e.g., arithmetic → logic). |
| **Curvature-Based Pivot Detection** | Use differential geometry to formalize pivot word identification. |
| **Anisotropy as a Metric** | Correlate anisotropy with model performance on downstream tasks. |
| **Cross-Model Comparison** | Compare GPT-2, BERT, and T5 to see if geometric patterns are model-agnostic. |

---

## 📊 Contributors

### Omar Hany Darwish

- **GitHub**: [OmarHanyDarwish](https://github.com/OmarDarwish483)
- **LinkedIn**: [Omar Hany Darwish](https://www.linkedin.com/in/omardrwish/)
- **Email**: darwishomar158@gmail.com
# 🌸 Iris ML Pipeline

> A production-grade Machine Learning pipeline built with **TypeScript** and **TensorFlow.js** — classifying Iris flowers using a neural network.

[![CI](https://github.com/SaturnDHS/iris-ml-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/SaturnDHS/iris-ml-pipeline/actions)

## 🎯 What This Project Demonstrates

| ML Concept | Implementation |
|---|---|
| Data Loading | Embedded, type-safe Iris dataset (150 samples) |
| Feature Engineering | Min-max normalization, one-hot encoding |
| Train/Test Split | Stratified split preserving class balance |
| Model Architecture | Dense neural network (4→16→8→3) |
| Training | Adam optimizer, categorical cross-entropy loss |
| Evaluation | Accuracy, confusion matrix, precision/recall/F1 |
| Inference | Single-sample prediction with probabilities |

## 📁 Project Structure

```
iris-ml-pipeline/
├── src/
│   ├── data/
│   │   ├── irisDataset.ts      # Embedded dataset + type definitions
│   │   └── preprocessing.ts    # Normalization, encoding, splitting
│   ├── model/
│   │   └── irisModel.ts        # Neural network: create, train, evaluate, predict
│   ├── pipeline/
│   │   └── pipeline.ts         # End-to-end ML pipeline orchestrator
│   ├── utils/
│   │   ├── metrics.ts          # Accuracy, confusion matrix, F1 score
│   │   └── logger.ts           # Structured logging
│   └── index.ts                # Entry point
├── tests/
│   ├── preprocessing.test.ts
│   ├── metrics.test.ts
│   └── model.test.ts
├── .github/workflows/ci.yml   # GitHub Actions CI
├── tsconfig.json
├── .eslintrc.json
├── .prettierrc
└── vitest.config.ts
```

## 🚀 Quick Start

```bash
# Install dependencies
npm install

# Run the full ML pipeline
npm start

# Run tests
npm test

# Lint
npm run lint

# Format code
npm run format
```

## 🧠 How the Pipeline Works

```
┌──────────┐    ┌──────────────┐    ┌───────────┐    ┌──────────┐    ┌──────────┐
│ Load Data│ →  │ Preprocess   │ →  │ Build     │ →  │ Train    │ →  │ Evaluate │
│ (150     │    │ • Normalize  │    │ Model     │    │ 100      │    │ • Acc    │
│ samples) │    │ • One-hot    │    │ (4→16→8→3)│    │ epochs   │    │ • F1     │
│          │    │ • Split 80/20│    │           │    │          │    │ • CM     │
└──────────┘    └──────────────┘    └───────────┘    └──────────┘    └──────────┘
```

### Step-by-step:

1. **Load Data** — 150 Iris flower samples with 4 measurements each (sepal/petal length/width)
2. **Preprocess** — Normalize features to [0,1], one-hot encode labels, stratified 80/20 split
3. **Build Model** — A 3-layer dense neural network with ReLU and Softmax activations
4. **Train** — Adam optimizer minimizes categorical cross-entropy loss for 100 epochs
5. **Evaluate** — Full classification report: accuracy, confusion matrix, per-class precision/recall/F1

## 📊 Expected Output

```
🌸 Iris ML Pipeline — TensorFlow.js + TypeScript
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

═══════════════════════════════════════════════════
              📊 EVALUATION REPORT
═══════════════════════════════════════════════════
  Overall Accuracy : 96.7%
  Macro F1 Score   : 96.6%

  Per-Class Metrics:
  Class       Precision    Recall        F1   Support
  ────────────────────────────────────────────────────
  Setosa       100.0%    100.0%    100.0%        10
  Versicolor    90.0%    100.0%     94.7%        10
  Virginica    100.0%     90.0%     94.7%        10

🔮 Demo Predictions
──────────────────────────────────────────────────
  Typical Setosa:     Setosa     → [Setosa: 99.8% | ...]
  Typical Versicolor: Versicolor → [Versicolor: 93.2% | ...]
  Typical Virginica:  Virginica  → [Virginica: 97.5% | ...]
```

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| **TypeScript 5** | Type-safe code with strict mode |
| **TensorFlow.js** | Neural network training & inference |
| **Vitest** | Fast unit testing |
| **ESLint** | Code quality enforcement |
| **Prettier** | Consistent formatting |
| **GitHub Actions** | CI/CD pipeline |

## 📚 Resources

- **[TensorFlow.js Guide](https://www.tensorflow.org/js/guide)** — Official TF.js documentation
- **[Iris Dataset](https://archive.ics.uci.edu/ml/datasets/iris)** — UCI ML Repository

## 🤝 Extending This Project

Ideas to build on top of this:
- Add **model serialization** — save/load trained models
- Implement **cross-validation** for more robust evaluation
- Add a **REST API** (Express/Fastify) to serve predictions
- Build a **web frontend** to visualize training curves
- Try different **architectures** (dropout, batch normalization)

## License

MIT

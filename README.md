# Supervised Data Mining Classification

A runnable Java/Maven project comparing two classic supervised classification algorithms using [Weka](https://www.cs.waikato.ac.nz/ml/weka/):

- **J48** (`weka.classifiers.trees.J48`) — Ross Quinlan's C4.5 decision tree classifier
- **Naive Bayes** (`weka.classifiers.bayes.NaiveBayes`) — probabilistic Bayesian classifier with pluggable numeric estimators

Originally, this repository held two standalone Weka source files (`J48.java` and `NaiveBayes.java`). They are preserved under [`reference/`](reference/) for study and attribution, while `src/` provides a clean, tested, runnable CLI project backed by Maven (`weka-stable:3.8.7`).

## Project Structure

```text
.
├── pom.xml                                  # Maven build (Weka 3.8.7, JUnit 5, Exec plugin)
├── LICENSE                                  # GNU General Public License v3.0
├── data/
│   ├── iris.arff                            # Classic 150-instance numeric Iris dataset
│   └── weather.nominal.arff                 # Classic 14-instance nominal Weather dataset
├── reference/
│   ├── README.md                            # Provenance of original Weka source files
│   ├── J48.java                             # Original Weka J48 (rev. 11194)
│   └── NaiveBayes.java                      # Original Weka NaiveBayes (rev. 5928)
└── src/
    ├── main/java/com/github/garygaryzhang/classification/
    │   ├── ClassificationDemo.java          # CLI entrypoint and flag parsing
    │   └── ClassificationRunner.java        # Dataset loading, CV evaluation, report formatting
    └── test/java/com/github/garygaryzhang/classification/
        └── ClassificationRunnerTest.java    # JUnit 5 tests
```

## Quick Start

Requires **Java 17+** and **Maven 3.8+**.

```bash
# Run unit tests
mvn test

# Run the default comparison (data/iris.arff, 10-fold stratified CV)
mvn exec:java

# Run on the Weather nominal dataset (5-fold CV)
mvn exec:java -Dexec.args="--dataset data/weather.nominal.arff --folds 5"

# Pass algorithm-specific Weka options and hide full model output
mvn exec:java -Dexec.args='--dataset data/iris.arff --j48-opts "-U -M 3" --nb-opts "-K" --no-model'

# Show all CLI flags
mvn exec:java -Dexec.args="--help"
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--dataset <path>` | `data/iris.arff` | Path to an ARFF or CSV dataset |
| `--class-index <index>` | last attribute | 0-based target attribute index |
| `--folds <n>` | `10` | Number of stratified cross-validation folds (`>= 2`) |
| `--seed <n>` | `42` | Random seed for deterministic fold shuffling |
| `--j48-opts "<opts>"` | *(defaults)* | Weka flags passed to `J48` (e.g. `"-U -M 3"`) |
| `--nb-opts "<opts>"` | *(defaults)* | Weka flags passed to `NaiveBayes` (e.g. `"-K"`) |
| `--no-model` | off | Hide the learned decision tree and probability tables |
| `-h`, `--help` | off | Print usage and exit |

## Algorithm Comparison

| Aspect | J48 (C4.5 Decision Tree) | Naive Bayes |
| --- | --- | --- |
| **Model family** | Discriminative rule/tree model | Generative probabilistic model |
| **Core idea** | Recursively splits attributes using normalized information gain (gain ratio) | Applies Bayes' theorem assuming conditional independence of features given the class |
| **Numeric attributes** | Binary threshold splits with optional MDL correction | Gaussian (normal) estimator by default; supports kernel density (`-K`) or supervised discretization (`-D`) |
| **Strengths** | Interpretable rules; captures feature interactions | Fast, simple, works well on small datasets and high-dimensional data |
| **Limitations** | Prone to variance on very small datasets | Independence assumption can hurt when features are strongly correlated |
| **Common Weka flags** | `-U` (unpruned), `-C` (confidence), `-M` (min leaf size), `-R` (reduced-error pruning), `-B` (binary splits) | `-K` (kernel density estimator), `-D` (supervised discretization), `-O` (old output format) |

## Sample Results

Stratified cross-validation results captured from running `mvn exec:java` with default classifier settings (`seed=42`):

| Dataset | Folds | Classifier | Accuracy | Kappa | Precision | Recall | F1 | Correct / Total |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `data/iris.arff` | 10 | J48 (Decision Tree) | 94.67% | 0.9200 | 0.9475 | 0.9467 | 0.9469 | 142 / 150 |
| `data/iris.arff` | 10 | Naive Bayes | 96.00% | 0.9400 | 0.9605 | 0.9600 | 0.9600 | 144 / 150 |
| `data/weather.nominal.arff` | 5 | J48 (Decision Tree) | 50.00% | -0.0426 | 0.5208 | 0.5000 | 0.5080 | 7 / 14 |
| `data/weather.nominal.arff` | 5 | Naive Bayes | 64.29% | 0.1860 | 0.6286 | 0.6429 | 0.6324 | 9 / 14 |

> On the 14-instance Weather dataset, the small sample size makes variance high for decision tree splits under cross-validation, while the learned full-dataset tree still neatly recovers the textbook `outlook -> humidity / windy` rules.

<details>
<summary>Example Iris output (truncated)</summary>

```text
Classifier               Accuracy    Kappa  Precision     Recall         F1  Correct/Total
------------------------------------------------------------------------
J48 (Decision Tree)        94.67%   0.9200     0.9475     0.9467     0.9469  142/150
Naive Bayes                96.00%   0.9400     0.9605     0.9600     0.9600  144/150

J48 pruned tree
------------------

petalwidth <= 0.6: Iris-setosa (50.0)
petalwidth > 0.6
|   petalwidth <= 1.7
|   |   petallength <= 4.9: Iris-versicolor (48.0/1.0)
|   |   petallength > 4.9
|   |   |   petalwidth <= 1.5: Iris-virginica (3.0)
|   |   |   petalwidth > 1.5: Iris-versicolor (3.0/1.0)
|   petalwidth > 1.7: Iris-virginica (46.0/1.0)

Number of Leaves  : 	5
Size of the tree : 	9
```

</details>

## References & Attribution

- **Weka** (Waikato Environment for Knowledge Analysis), Machine Learning Group, University of Waikato: <https://www.cs.waikato.ac.nz/ml/weka/>
- Ross Quinlan (1993). *C4.5: Programs for Machine Learning*. Morgan Kaufmann Publishers.
- George H. John & Pat Langley (1995). *Estimating Continuous Distributions in Bayesian Classifiers*. UAI, pp. 338–345.
- Original reference files in [`reference/`](reference/) remain copyright University of Waikato under their original GPL headers.

## License

Licensed under the [GNU General Public License v3.0](LICENSE) (consistent with Weka 3.8 and `reference/J48.java`).

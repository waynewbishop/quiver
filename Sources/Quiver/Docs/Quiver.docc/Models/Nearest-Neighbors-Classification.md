# K-Nearest Neighbors

Classify samples or predict numbers by finding the closest training examples.

## Overview

K-Nearest Neighbors is one of the most intuitive algorithms in machine learning. Given a new sample, it finds the `k` closest points in the training data. For classification it predicts the most common label among them, and for regression it averages their targets. Unlike models that compute parameters during fitting, KNN defers all computation to prediction time. This makes fit instantaneous but prediction proportionally slower as the training set grows. This makes Nearest Neighbors a "lazy learner," in contrast to `GaussianNaiveBayes` and `LinearRegression` that do their heavy work up front.

### How it works

For each new sample, the algorithm measures the **distance** from that sample to every training point, selects the closest neighbors `(k)` by sorting those distances, and assigns the most common label among them. The algorithm's simplicity is its strength: no assumptions about how the data is distributed, no parameters to optimize, and the decision boundary adapts automatically to the shape of the data. The tradeoff is that prediction requires scanning the entire training set for every query.

![Query point surrounded by labeled neighbors with the closest k highlighted](diagram-nearest-neighbors)

### The distance connection

Nearest Neighbors relies on Euclidean distance, the straight-line distance between two points in n-dimensional space, computed as √Σ(aᵢ − bᵢ)². The prediction loop inlines this formula directly rather than building intermediate vectors, keeping each query fast. The same concept powers centroid assignment in `KMeans` and similarity operations in <doc:Similarity-Operations>. Understanding this single linear algebra concept, that vectors are points in space and distance measures how far apart they are, unlocks classification, clustering, and similarity search simultaneously.

> Note: Distance builds on vector subtraction. Each (aᵢ − bᵢ) term is one element of the difference vector. For a deeper look at how vector arithmetic works geometrically, see [Vectors](https://waynewbishop.github.io/swift-algorithms/20-vectors.html) in Swift Algorithms & Data Structures.

### Fitting a model

The `fit(features:labels:k:metric:weight:)` static method stores the training data and returns a ready-to-use model. Because Nearest Neighbors is a lazy learner, fitting is instantaneous. No computation happens until prediction:

```swift
import Quiver

// Training data: 4 samples with 2 features each
let features: [[Double]] = [
    [1.0, 2.0], [1.5, 1.8],   // class 0
    [5.0, 8.0], [6.0, 9.0]    // class 1
]
let labels = [0, 0, 1, 1]

let model = KNearestNeighbors.fit(features: features, labels: labels, k: 3)
```

### Making predictions

The `predict(_:)` method classifies new samples by finding their nearest neighbors and voting:

```swift
import Quiver

let newSamples: [[Double]] = [[2.0, 2.5], [5.5, 7.0]]
let predictions = model.predict(newSamples)
// [0, 1]
```

> Experiment: **The Quiver Notebook** is the right place to see how `k` shapes the decision. Pick a query point near a class boundary and sweep `k` from 1 to 9 — the predicted label flips when `k` is small and stabilizes as `k` grows, exactly as the bias–variance trade-off predicts. See <doc:Quiver-Notebook>.

### Choosing k

The parameter `k` determines how many training vectors the algorithm consults when classifying a new point. After measuring the distance from the new sample to every training vector, the algorithm selects the `k` closest ones and uses their labels to vote on the prediction. A higher `k` means more vectors influence the decision, while a lower `k` means fewer, potentially just one, determine the outcome.

The value of `k` controls the tradeoff between sensitivity and smoothness. A small `k` (e.g., 1 or 3) is sensitive to local patterns, capturing fine-grained boundaries but may [overfit](<doc:Machine-Learning-Primer>) to noisy data points. A large `k` (e.g., 15 or 21) produces smoother decision boundaries that are more resistant to noise but may miss local structure. With two classes and uniform voting, choosing an odd value avoids ties: with `k=4`, a 2-2 split requires a tiebreaker, while `k=3` guarantees one class always wins. With three or more classes, or with distance-weighted voting, an odd `k` no longer rules out a tie, and Quiver breaks it in favor of the nearest neighbor carrying a tied label. A common starting point is `k = √n` where `n` is the number of training samples, rounded to the nearest odd number. That heuristic gives a reasonable first guess, but the principled way to choose `k` is cross-validation: try a range of values, measure accuracy on held-out data for each, and keep the `k` that performs best.

### Distance metrics

Quiver supports six distance metrics via the `DistanceMetric` enum. The same enum drives `distance(to:metric:)` on plain arrays (see <doc:Vector-Operations>), so any metric can be measured on a single pair of vectors before it ranks a training set:

| Metric | Measures | Reach for it when |
|---|---|---|
| `.euclidean` (default) | Straight-line distance, `√Σ(aᵢ − bᵢ)²` | Features share a scale and magnitude matters |
| `.manhattan` | Grid-step distance, `Σ\|aᵢ − bᵢ\|` | Outliers should count linearly, not squared |
| `.chebyshev` | The single largest axis gap, `max\|aᵢ − bᵢ\|` | One worst-fitting feature should decide the match |
| `.squaredEuclidean` | Euclidean without the square root, `Σ(aᵢ − bᵢ)²` | You only need the ranking and want the speed |
| `.cosine` | Angle between vectors, `1 − similarity` | Direction matters more than magnitude (embeddings) |
| `.minkowski(p:)` | The general Lᵖ form, `(Σ\|aᵢ − bᵢ\|ᵖ)^(1/p)` | You want to tune between Manhattan and Chebyshev |

**Euclidean distance** (default) measures straight-line distance between points. Euclidean distance works well when features have similar scales, but can be dominated by high-magnitude features when scales differ. The `StandardScaler` type is the recommended choice for distance-based classifiers because it centers each feature at zero with unit variance, preventing any single feature from dominating the distance calculation. The `FeatureScaler` type (min-max scaling) is an alternative when a bounded [0, 1] range is preferred:

```swift
import Quiver

// Learn mean/std from training data
let scaler = StandardScaler.fit(features: trainX)

// Scale training features to zero mean, unit variance
let model = KNearestNeighbors.fit(
    features: scaler.transform(trainX),
    labels: trainY,
    k: 5,
    metric: .euclidean
)

// Scale test data using training statistics (prevents data leakage)
let predictions = model.predict(scaler.transform(testX))
```

> Note: When we only need the ranking of neighbors and not the distances themselves, `.squaredEuclidean` drops the final square root. It orders points exactly as `.euclidean` does, so with uniform voting the classification is identical, while saving one square root per comparison. With `VoteWeight/distance` the weights become `1 / d²` rather than `1 / d`, which can change the predicted class. Its values are not true distances, though, and should not be read as straight-line lengths or compared across differently scaled problems.

**Cosine distance** measures the angle between vectors, ignoring their magnitude. Cosine distance is preferred for text embeddings and other cases where direction matters more than scale:

```swift
import Quiver

let model = KNearestNeighbors.fit(
    features: embeddings,
    labels: categories,
    k: 5,
    metric: .cosine
)
```

> Note: Cosine similarity measures how closely two vectors point in the same direction, so a high score means similar. **Cosine distance** flips this: `1 − similarity`, so a low score means similar. Nearest Neighbors uses the distance form because the algorithm looks for the smallest values to find the closest neighbors. For more on cosine similarity, see <doc:Similarity-Operations>.

**Manhattan distance** sums the absolute differences along each axis, the number of grid steps between two points. For the points `[1, 2]` and `[4, 6]`, Manhattan distance is `|4 − 1| + |6 − 2| = 7`, compared with the Euclidean straight-line distance of `5`. It is more robust to outliers than Euclidean, since a large per-feature difference contributes linearly rather than squared. Like Euclidean, it is scale-sensitive, so the same scaling advice applies:

```swift
import Quiver

let model = KNearestNeighbors.fit(
    features: trainX,
    labels: trainY,
    k: 5,
    metric: .manhattan
)
```

**Minkowski distance** is the general form that ties the others together. Manhattan, Euclidean, and Chebyshev are all special cases of it: `p = 1` gives Manhattan, `p = 2` gives Euclidean, and as `p → ∞` the sum is dominated by the single largest axis gap, which is Chebyshev. Tuning `p` interpolates between counting every difference and being decided by the worst one, so we can dial in how harshly large per-feature gaps are penalized. Chebyshev is also available directly as `.chebyshev`, since the `p → ∞` limit cannot be evaluated with a finite exponent:

```swift
import Quiver

// p between 1 and 2 sits between Manhattan and Euclidean
let model = KNearestNeighbors.fit(
    features: trainX,
    labels: trainY,
    k: 5,
    metric: .minkowski(p: 1.5)
)
```

### Vote weighting

By default, each neighbor gets one vote (`VoteWeight/uniform`). With `k: 3`, if the three nearest neighbors have labels [0, 1, 1], label 1 wins 2–1 regardless of how close or far each neighbor is.

With `VoteWeight/distance`, closer neighbors get more influence, so their vote is weighted by `1 / distance`. Consider a new sample where the three nearest neighbors are:

- Label 0 at distance 0.1 → weight 10.0
- Label 1 at distance 0.8 → weight 1.25
- Label 1 at distance 0.9 → weight 1.11

Under uniform voting, label 1 wins 2–1. Under distance weighting, label 0 wins 10.0 to 2.36, because the single very close neighbor outweighs two distant ones. This matters near decision boundaries where the closest point should have the strongest say:

```swift
import Quiver

// Distance-weighted: a single very close neighbor can outweigh
// several distant neighbors from another class
let model = KNearestNeighbors.fit(
    features: features,
    labels: labels,
    k: 5,
    weight: .distance
)
```

### The full pipeline

A typical workflow combines data splitting, optional scaling, model fitting, and evaluation:

```swift
import Quiver

// 10 flowers: petal length, petal width
let features: [[Double]] = [
    [1.4, 0.2], [1.3, 0.2], [1.5, 0.1], [4.5, 1.5],
    [4.7, 1.4], [4.9, 1.5], [5.1, 1.8], [1.6, 0.2],
    [5.9, 2.1], [4.0, 1.3]
]

// 0 = setosa, 1 = versicolor/virginica
let labels = [0, 0, 0, 1, 1, 1, 1, 0, 1, 1]

// Split
let (trainX, testX) = features.trainTestSplit(testRatio: 0.3, seed: 42)
let (trainY, testY) = labels.trainTestSplit(testRatio: 0.3, seed: 42)

// Scale, fit, predict, evaluate
let scaler = StandardScaler.fit(features: trainX)
let model = KNearestNeighbors.fit(
    features: scaler.transform(trainX),
    labels: trainY,
    k: 3
)
let predictions = model.predict(scaler.transform(testX))
let cm = predictions.confusionMatrix(actual: testY)
print("Accuracy: \(cm.accuracy)")
```

### Organizing data with Panel

The same pipeline using `Panel` eliminates the need to split features and labels separately. One split keeps all columns aligned automatically:

```swift
import Quiver

let data = Panel([
    ("petalLength", [1.4, 1.3, 1.5, 4.5, 4.7, 4.9, 5.1, 1.6, 5.9, 4.0]),
    ("petalWidth",  [0.2, 0.2, 0.1, 1.5, 1.4, 1.5, 1.8, 0.2, 2.1, 1.3]),
    ("species",     [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
])

// One split — features and labels stay aligned without matching seeds
let (train, test) = data.trainTestSplit(testRatio: 0.3, seed: 42)
let featureColumns = ["petalLength", "petalWidth"]

// Scale, fit, predict, evaluate — same API
let scaler = StandardScaler.fit(features: train.toMatrix(columns: featureColumns))
let model = KNearestNeighbors.fit(
    features: scaler.transform(train.toMatrix(columns: featureColumns)),
    labels: train.labels("species"),
    k: 3
)
let predictions = model.predict(scaler.transform(test.toMatrix(columns: featureColumns)))
let cm = predictions.confusionMatrix(actual: test.labels("species"))
print("Accuracy: \(cm.accuracy)")
```

The `Panel` type is entirely optional. The classifier accepts arrays directly, and developers who prefer working with raw arrays can continue to do so. See <doc:Working-With-Panels> for the type itself and <doc:Panel-Workflows> for the train-test-predict pattern with named columns, including the typed snapshot a panel returns from `summary()`.

> Tip: When scaling is part of the workflow, `Pipeline` bundles the scaler and model into a single value type. It scales inputs automatically at prediction time and encodes both as one JSON blob. See <doc:Working-With-Pipelines> for details.

### Structured results with classify

The `predict(_:)` method returns raw class labels as `[Int]`, ideal for evaluation metrics like `accuracy` and `classificationReport`. When exploring results interactively, `classify(_:)` groups the inputs by their predicted label, returning `Classification` objects that pair each label with its assigned points:

```swift
import Quiver

let results = model.classify([[2.0, 2.5], [5.5, 7.0], [6.0, 8.0]])
for group in results {
    print("Class \(group.label): \(group.count) points")
    for point in group {
        print("  \(point)")
    }
}
```

Each `Classification` result conforms to `Sequence`, the same Swift protocol that powers `for-in` loops across the language. Iterating a classification group gives us its data points directly, just like iterating an `Array`.

> Tip: Use `predict(_:)` when feeding results into evaluation methods like `accuracy`, `classificationReport`, or `confusionMatrix`.

### Predicting numbers with the regressor

The same neighbor search predicts a number instead of a label. `KNearestNeighborsRegressor` finds the `k` closest training samples and returns the average of their targets, so it takes `targets:` where the classifier takes `labels:`. The metric and the weighting work exactly as they do for classification.

```swift
import Quiver

let sqft = [[1000.0], [1500.0], [2000.0], [2500.0], [3000.0]]
let prices = [150000.0, 200000.0, 260000.0, 310000.0, 370000.0]

let model = KNearestNeighborsRegressor.fit(features: sqft, targets: prices, k: 2)
print(model)
// KNearestNeighborsRegressor: k=2, euclidean, 5 training points, 1 features

let sizes = [[1800.0]]
model.predict(sizes)   // [230000.0]
```

The two nearest sizes to 1,800 square feet are 1,500 and 2,000, so the prediction is the average of their prices. Because every prediction is an average of training targets, the regressor follows curves a straight line cannot, and it never predicts beyond the range of the targets it was trained on. With `weight: .distance`, closer neighbors count for more, and the same query predicts `236000.0` because the 2,000 square foot house is nearer than the 1,500 square foot one.

### When to use Nearest Neighbors

Nearest Neighbors works best when:
- The dataset is small to medium (hundreds to low thousands of samples)
- The decision boundary is irregular and hard to model parametrically
- There is no strong prior about data distribution
- Interpretability matters, because it is easy to explain "these are the 5 most similar cases"

Nearest Neighbors struggles with large datasets (prediction scans every training point), high-dimensional data (the "curse of dimensionality" makes distances less meaningful), and features on different scales (use `StandardScaler` to mitigate). The curse of dimensionality has a concrete mechanism: as the number of features grows, the nearest and farthest neighbors become almost equidistant, so the majority vote loses its power to separate the classes. Because a lazy learner has no coefficients to inspect, we judge it entirely by how it classifies held-out data; see <doc:Model-Interpretation-Primer> for evaluating non-parametric models by their prediction structure.

### Safe by design

The `KNearestNeighbors` model follows the same immutable-struct pattern as `GaussianNaiveBayes` and `LinearRegression`. The model is always ready to use after `fit`, training data stays separate from test data, and reproducible splits ensure consistent results. Models and their `Classification` results also conform to Swift's `Equatable` protocol.

## Topics

### Model
- ``KNearestNeighbors``
- ``KNearestNeighborsRegressor``

### Training
- ``KNearestNeighbors/fit(features:labels:k:metric:weight:)``
- ``KNearestNeighborsRegressor/fit(features:targets:k:metric:weight:)``

### Prediction
- ``KNearestNeighbors/predict(_:)``
- ``KNearestNeighbors/classify(_:)``
- ``KNearestNeighborsRegressor/predict(_:)``

### Classification result
- ``Classification``
- ``Classifier``

### Configuration
- ``DistanceMetric``
- ``VoteWeight``

### Related
- <doc:Working-With-Pipelines>
- <doc:Feature-Scaling>
- <doc:Machine-Learning-Primer>
- <doc:Naive-Bayes>
- <doc:Linear-Regression>

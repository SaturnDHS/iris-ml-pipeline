/**
 * Iris Neural Network Model
 *
 * Architecture: Simple dense (fully-connected) network
 *   Input (4) → Dense(16, relu) → Dense(8, relu) → Dense(3, softmax)
 *
 * WHY this architecture?
 *   - Iris is a small, low-dimensional dataset — a deep network would overfit.
 *   - Two hidden layers capture non-linear boundaries between classes.
 *   - Softmax output gives class probabilities for multi-class classification.
 */

import * as tf from '@tensorflow/tfjs';
import { NUM_FEATURES, NUM_CLASSES } from '../data/irisDataset';
import { TensorData, NormalizationParams, normalizeFeatures } from '../data/preprocessing';
import type { IrisFeatures } from '../data/irisDataset';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface TrainConfig {
    epochs: number;
    batchSize: number;
    validationSplit: number;
    learningRate: number;
    verbose: 0 | 1 | 2;
}

export interface TrainResult {
    model: tf.Sequential;
    history: tf.History;
}

export interface EvaluationResult {
    loss: number;
    accuracy: number;
}

// ---------------------------------------------------------------------------
// Default Config
// ---------------------------------------------------------------------------

export const DEFAULT_TRAIN_CONFIG: TrainConfig = {
    epochs: 100,
    batchSize: 16,
    validationSplit: 0.15,
    learningRate: 0.01,
    verbose: 1,
};

// ---------------------------------------------------------------------------
// Model Creation
// ---------------------------------------------------------------------------

/**
 * Creates and compiles the Iris classifier model.
 *
 * CONCEPTS DEMONSTRATED:
 *   - tf.sequential() — builds a linear stack of layers
 *   - Dense layers — every neuron connects to every neuron in the next layer
 *   - ReLU activation — introduces non-linearity, avoids vanishing gradient
 *   - Softmax — normalizes output into a probability distribution
 *   - Adam optimizer — adaptive learning rate, industry standard
 *   - Categorical cross-entropy — standard loss for multi-class classification
 */
export function createModel(learningRate: number = DEFAULT_TRAIN_CONFIG.learningRate): tf.Sequential {
    const model = tf.sequential();

    // Hidden layer 1: 16 neurons with ReLU
    model.add(
        tf.layers.dense({
            inputShape: [NUM_FEATURES],
            units: 16,
            activation: 'relu',
            kernelInitializer: 'heNormal',
        }),
    );

    // Hidden layer 2: 8 neurons with ReLU
    model.add(
        tf.layers.dense({
            units: 8,
            activation: 'relu',
            kernelInitializer: 'heNormal',
        }),
    );

    // Output layer: 3 neurons (one per class) with Softmax
    model.add(
        tf.layers.dense({
            units: NUM_CLASSES,
            activation: 'softmax',
        }),
    );

    // Compile with Adam optimizer and categorical cross-entropy loss
    model.compile({
        optimizer: tf.train.adam(learningRate),
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy'],
    });

    return model;
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

/**
 * Trains the model on the provided training data.
 */
export async function trainModel(
    model: tf.Sequential,
    trainData: TensorData,
    config: Partial<TrainConfig> = {},
): Promise<TrainResult> {
    const cfg = { ...DEFAULT_TRAIN_CONFIG, ...config };

    const history = await model.fit(trainData.features, trainData.labels, {
        epochs: cfg.epochs,
        batchSize: cfg.batchSize,
        validationSplit: cfg.validationSplit,
        verbose: cfg.verbose,
        callbacks: {
            onEpochEnd: (epoch: number, logs?: tf.Logs) => {
                if (cfg.verbose >= 1 && logs) {
                    // Log every 20 epochs to avoid flooding the console
                    if (epoch % 20 === 0 || epoch === cfg.epochs - 1) {
                        console.log(
                            `  Epoch ${epoch + 1}/${cfg.epochs} — ` +
                            `loss: ${logs['loss']?.toFixed(4)} | acc: ${logs['acc']?.toFixed(4)} | ` +
                            `val_loss: ${logs['val_loss']?.toFixed(4)} | val_acc: ${logs['val_acc']?.toFixed(4)}`,
                        );
                    }
                }
            },
        },
    });

    return { model, history };
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

/**
 * Evaluates model on a test dataset, returning loss and accuracy.
 */
export function evaluateModel(model: tf.Sequential, testData: TensorData): EvaluationResult {
    const result = model.evaluate(testData.features, testData.labels) as tf.Scalar[];
    const loss = result[0].dataSync()[0];
    const accuracy = result[1].dataSync()[0];
    return { loss, accuracy };
}

// ---------------------------------------------------------------------------
// Prediction
// ---------------------------------------------------------------------------

/**
 * Returns the predicted class index for a single feature vector.
 */
export function predict(
    model: tf.Sequential,
    features: IrisFeatures,
    normParams: NormalizationParams,
): number {
    const normalized = normalizeFeatures([features], normParams);
    const input = tf.tensor2d(normalized);
    const prediction = model.predict(input) as tf.Tensor;
    const classIndex = prediction.argMax(-1).dataSync()[0];

    // Clean up tensors to prevent memory leaks
    input.dispose();
    prediction.dispose();

    return classIndex;
}

/**
 * Returns class probabilities for a single feature vector.
 */
export function predictProbabilities(
    model: tf.Sequential,
    features: IrisFeatures,
    normParams: NormalizationParams,
): number[] {
    const normalized = normalizeFeatures([features], normParams);
    const input = tf.tensor2d(normalized);
    const prediction = model.predict(input) as tf.Tensor;
    const probabilities = Array.from(prediction.dataSync()) as number[];

    input.dispose();
    prediction.dispose();

    return probabilities;
}

// ---------------------------------------------------------------------------
// Model I/O
// ---------------------------------------------------------------------------

/**
 * Saves the model to the given directory.
 */
export async function saveModel(model: tf.Sequential, dirPath: string): Promise<void> {
    await model.save(`file://${dirPath}`);
    console.log(`✅ Model saved to ${dirPath}`);
}

/**
 * Loads a model from the given directory.
 */
export async function loadModel(dirPath: string): Promise<tf.Sequential> {
    const model = (await tf.loadLayersModel(`file://${dirPath}/model.json`)) as tf.Sequential;
    console.log(`✅ Model loaded from ${dirPath}`);
    return model;
}

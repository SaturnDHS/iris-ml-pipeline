/**
 * Tests for Iris Model
 *
 * These tests verify the model architecture and basic training behavior.
 * We keep training short (few epochs) so tests run fast.
 */

import { describe, it, expect } from 'vitest';
import * as tf from '@tensorflow/tfjs';
import { createModel, trainModel } from '../src/model/irisModel';
import { loadIrisDataset } from '../src/data/irisDataset';
import { prepareData } from '../src/data/preprocessing';

describe('createModel', () => {
    it('should create a model with the correct input shape', () => {
        const model = createModel();
        const inputShape = model.inputs[0].shape;
        // Input shape should be [null, 4] (batch, features)
        expect(inputShape[1]).toBe(4);
    });

    it('should have 3 output units (one per class)', () => {
        const model = createModel();
        const outputShape = model.outputs[0].shape;
        expect(outputShape[1]).toBe(3);
    });

    it('should have 3 layers (2 hidden + 1 output)', () => {
        const model = createModel();
        expect(model.layers.length).toBe(3);
    });
});

describe('trainModel', () => {
    it('should decrease loss after training', async () => {
        const model = createModel();
        const samples = loadIrisDataset();
        const { train } = prepareData(samples, 0.2, 42);

        // Get initial loss
        const [initialLoss] = model.evaluate(train.features, train.labels) as tf.Scalar[];
        const initialLossVal = initialLoss.dataSync()[0];

        // Train for a few epochs
        await trainModel(model, train, { epochs: 20, verbose: 0 });

        // Get final loss
        const [finalLoss] = model.evaluate(train.features, train.labels) as tf.Scalar[];
        const finalLossVal = finalLoss.dataSync()[0];

        expect(finalLossVal).toBeLessThan(initialLossVal);

        // Cleanup
        train.features.dispose();
        train.labels.dispose();
    });
});

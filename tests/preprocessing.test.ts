/**
 * Tests for Data Preprocessing Utilities
 */

import { describe, it, expect } from 'vitest';
import {
    computeNormParams,
    normalizeFeatures,
    oneHotEncode,
    stratifiedSplit,
} from '../src/data/preprocessing';
import { loadIrisDataset, IrisLabel, IrisFeatures } from '../src/data/irisDataset';

describe('computeNormParams', () => {
    it('should compute correct min and max values', () => {
        const features: IrisFeatures[] = [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [3, 4, 5, 6],
        ];
        const params = computeNormParams(features);
        expect(params.min).toEqual([1, 2, 3, 4]);
        expect(params.max).toEqual([5, 6, 7, 8]);
    });

    it('should handle single sample', () => {
        const features: IrisFeatures[] = [[2, 3, 4, 5]];
        const params = computeNormParams(features);
        expect(params.min).toEqual([2, 3, 4, 5]);
        expect(params.max).toEqual([2, 3, 4, 5]);
    });
});

describe('normalizeFeatures', () => {
    it('should normalize values to [0, 1] range', () => {
        const features: IrisFeatures[] = [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [3, 4, 5, 6],
        ];
        const params = computeNormParams(features);
        const normalized = normalizeFeatures(features, params);

        // First row should be all 0s (minimums)
        expect(normalized[0]).toEqual([0, 0, 0, 0]);
        // Last row should be all 0.5 (midpoints)
        expect(normalized[2]).toEqual([0.5, 0.5, 0.5, 0.5]);
        // Second row should be all 1s (maximums)
        expect(normalized[1]).toEqual([1, 1, 1, 1]);
    });

    it('should handle zero-range features (constant column)', () => {
        const features: IrisFeatures[] = [
            [5, 2, 3, 4],
            [5, 6, 7, 8],
        ];
        const params = computeNormParams(features);
        const normalized = normalizeFeatures(features, params);

        // Constant column should become 0
        expect(normalized[0][0]).toBe(0);
        expect(normalized[1][0]).toBe(0);
    });
});

describe('oneHotEncode', () => {
    it('should encode labels correctly', () => {
        const labels = [IrisLabel.Setosa, IrisLabel.Versicolor, IrisLabel.Virginica];
        const encoded = oneHotEncode(labels, 3);

        expect(encoded).toEqual([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ]);
    });

    it('should handle repeated labels', () => {
        const labels = [IrisLabel.Setosa, IrisLabel.Setosa];
        const encoded = oneHotEncode(labels, 3);

        expect(encoded).toEqual([
            [1, 0, 0],
            [1, 0, 0],
        ]);
    });
});

describe('stratifiedSplit', () => {
    it('should preserve class proportions', () => {
        const samples = loadIrisDataset();
        const { trainSamples, testSamples } = stratifiedSplit(samples, 0.2, 42);

        // Total should be preserved
        expect(trainSamples.length + testSamples.length).toBe(150);

        // Each class should have samples in both sets
        for (const label of [IrisLabel.Setosa, IrisLabel.Versicolor, IrisLabel.Virginica]) {
            const trainCount = trainSamples.filter((s) => s.label === label).length;
            const testCount = testSamples.filter((s) => s.label === label).length;
            expect(trainCount).toBeGreaterThan(0);
            expect(testCount).toBeGreaterThan(0);
            // Original has 50 per class, 20% split → ~10 test, ~40 train
            expect(testCount).toBeGreaterThanOrEqual(8);
            expect(testCount).toBeLessThanOrEqual(12);
        }
    });

    it('should be deterministic with the same seed', () => {
        const samples = loadIrisDataset();
        const split1 = stratifiedSplit(samples, 0.2, 42);
        const split2 = stratifiedSplit(samples, 0.2, 42);

        expect(split1.trainSamples.length).toBe(split2.trainSamples.length);
        expect(split1.testSamples.length).toBe(split2.testSamples.length);
    });
});

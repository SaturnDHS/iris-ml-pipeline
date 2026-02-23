/**
 * Tests for Evaluation Metrics
 */

import { describe, it, expect } from 'vitest';
import {
    computeAccuracy,
    buildConfusionMatrix,
    computePerClassMetrics,
    generateReport,
} from '../src/utils/metrics';

describe('computeAccuracy', () => {
    it('should return 1.0 for perfect predictions', () => {
        expect(computeAccuracy([0, 1, 2, 0, 1], [0, 1, 2, 0, 1])).toBe(1.0);
    });

    it('should return 0.0 for all-wrong predictions', () => {
        expect(computeAccuracy([0, 0, 0], [1, 1, 1])).toBe(0.0);
    });

    it('should return correct fraction', () => {
        expect(computeAccuracy([0, 1, 2, 1], [0, 1, 0, 1])).toBe(0.75);
    });

    it('should throw on empty arrays', () => {
        expect(() => computeAccuracy([], [])).toThrow();
    });

    it('should throw on mismatched lengths', () => {
        expect(() => computeAccuracy([0, 1], [0])).toThrow();
    });
});

describe('buildConfusionMatrix', () => {
    it('should build a correct 3x3 matrix', () => {
        const predicted = [0, 0, 1, 2, 2, 1];
        const actual = [0, 1, 1, 2, 0, 1];
        const cm = buildConfusionMatrix(predicted, actual, 3);

        // actual=0: predicted 0→1, predicted 2→1
        expect(cm.matrix[0][0]).toBe(1); // correct setosa
        expect(cm.matrix[0][2]).toBe(1); // setosa misclassified as virginica
        // actual=1: predicted 0→1, predicted 1→2
        expect(cm.matrix[1][0]).toBe(1); // versicolor misclassified as setosa
        expect(cm.matrix[1][1]).toBe(2); // correct versicolor
        // actual=2: predicted 2→1
        expect(cm.matrix[2][2]).toBe(1); // correct virginica
    });
});

describe('computePerClassMetrics', () => {
    it('should compute correct precision and recall', () => {
        // Perfect classification
        const predicted = [0, 0, 1, 1, 2, 2];
        const actual = [0, 0, 1, 1, 2, 2];
        const cm = buildConfusionMatrix(predicted, actual, 3);
        const metrics = computePerClassMetrics(cm);

        for (const m of metrics) {
            expect(m.precision).toBe(1.0);
            expect(m.recall).toBe(1.0);
            expect(m.f1Score).toBe(1.0);
        }
    });

    it('should handle a class with no true positives', () => {
        // Class 2 never predicted correctly
        const predicted = [0, 0, 0, 1, 1, 1];
        const actual = [0, 0, 2, 1, 1, 2];
        const cm = buildConfusionMatrix(predicted, actual, 3);
        const metrics = computePerClassMetrics(cm);

        // Class 2 has recall 0 (never correctly identified)
        expect(metrics[2].recall).toBe(0);
        expect(metrics[2].f1Score).toBe(0);
    });
});

describe('generateReport', () => {
    it('should produce a complete report', () => {
        const predicted = [0, 1, 2, 0, 1, 2, 0, 1, 2];
        const actual = [0, 1, 2, 0, 1, 2, 0, 1, 2];
        const report = generateReport(predicted, actual);

        expect(report.accuracy).toBe(1.0);
        expect(report.macroF1).toBe(1.0);
        expect(report.confusionMatrix.matrix.length).toBe(3);
        expect(report.perClassMetrics.length).toBe(3);
    });
});

package com.parallelkmeans.parallel;

import com.parallelkmeans.model.PartialResult;
import com.parallelkmeans.model.ReductionResult;

import java.util.List;

public class ParallelReduction {

    public static ReductionResult reduce(List<PartialResult> parts, int totalPoints) {
        if (parts == null || parts.isEmpty()) {
            throw new IllegalArgumentException("No partial results to reduce.");
        }

        // 1) نعرف عدد الـ clusters والـ features ونجهز أماكن فاضية
        double[][] firstSums = parts.get(0).getClusterSums();
        int k = firstSums.length;
        int dimensions = firstSums[0].length;

        int[] assignments = new int[totalPoints];
        boolean[] filled = new boolean[totalPoints];
        double[][] sums = new double[k][dimensions];
        int[] counts = new int[k];

        // 2) نلف على تقرير كل جزء
        for (PartialResult part : parts) {
            int start = part.getStartIndex();
            int[] partAssignments = part.getAssignments();
            double[][] partSums = part.getClusterSums();
            int[] partCounts = part.getClusterCounts();

            if (partSums.length != k || partSums[0].length != dimensions) {
                throw new IllegalArgumentException("Partial results have different shapes.");
            }

            // 3) نحط كل نقطة في مكانها ونتأكد إنها مش متكررة
            for (int i = 0; i < partAssignments.length; i++) {
                if (filled[start + i]) {
                    throw new IllegalArgumentException("Point processed twice.");
                }
                filled[start + i] = true;
                assignments[start + i] = partAssignments[i];
            }

            // 4) نجمع الأعداد والمجاميع
            for (int c = 0; c < k; c++) {
                counts[c] += partCounts[c];
                for (int d = 0; d < dimensions; d++) {
                    sums[c][d] += partSums[c][d];
                }
            }
        }

        // 5) نتأكد إن مفيش نقطة ضاعت
        for (boolean done : filled) {
            if (!done) {
                throw new IllegalArgumentException("Some points are missing.");
            }
        }

        return new ReductionResult(assignments, sums, counts);
    }
}
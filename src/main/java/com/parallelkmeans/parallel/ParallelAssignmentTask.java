package com.parallelkmeans.parallel;

import java.util.List;
import java.util.concurrent.RecursiveTask;

import com.parallelkmeans.model.Point;
import com.parallelkmeans.model.Centroid;
import com.parallelkmeans.model.PartialResult;
import com.parallelkmeans.distance.DistanceMetric;

public class ParallelAssignmentTask
        extends RecursiveTask<PartialResult> {

    private static final long serialVersionUID = 1L;

    private final int threshold;

    private final List<Point> points;
    private final List<Centroid> centroids;
       private final DistanceMetric distanceMetric;

    private final int start;
    private final int end;

    public ParallelAssignmentTask(
            List<Point> points,
            List<Centroid> centroids,
            DistanceMetric distanceMetric,
            int start,
            int end,
            int threshold) {

        if (points == null || centroids == null ||
            distanceMetric == null) {

            throw new IllegalArgumentException(
                "Input data cannot be null."
            );
        }

        if (points.isEmpty() || centroids.isEmpty()) {

            throw new IllegalArgumentException(
                "Points and centroids cannot be empty."
            );
        }

        if (start < 0 || end > points.size() || start >= end) {

            throw new IllegalArgumentException(
                "Invalid task range."
            );
        }

        this.points = points;
        this.centroids = centroids;
        this.distanceMetric = distanceMetric;
        this.start = start;
        this.end = end;
                if (threshold <= 0) {
            throw new IllegalArgumentException(
                "Threshold must be positive."
            );
        }
        this.threshold = threshold;
    }

    @Override
    protected PartialResult compute() {

        int length = end - start;

        if (length <= threshold) {
            return calculateAssignments();
        }

        int middle = start + length / 2;

               ParallelAssignmentTask leftTask =
            new ParallelAssignmentTask(
                points,
                centroids,
                distanceMetric,
                start,
                middle,
                threshold
            );

        ParallelAssignmentTask rightTask =
            new ParallelAssignmentTask(
                points,
                centroids,
                distanceMetric,
                middle,
                end,
                threshold
            );

        leftTask.fork();

        PartialResult rightResult = rightTask.compute();

        PartialResult leftResult = leftTask.join();

        return mergeResults(leftResult, rightResult);
    }

    private PartialResult calculateAssignments() {

        int k = centroids.size();
        int dimensions = points.get(start).getDimensions();
        int length = end - start;

        int[] assignments = new int[length];

        double[][] clusterSums =
            new double[k][dimensions];

        int[] clusterCounts = new int[k];

        for (int i = start; i < end; i++) {

            Point point = points.get(i);

            if (point.getDimensions() != dimensions) {
                throw new IllegalArgumentException(
                    "All points must have the same dimensions."
                );
            }

            int nearestCluster = 0;

            double minDistance =
                distanceMetric.calculate(
                    point,
                    centroids.get(0)
                );

            if (!Double.isFinite(minDistance) || minDistance < 0) {
                throw new IllegalStateException(
                    "Distance must be finite and non-negative."
                );
            }

            for (int j = 1; j < k; j++) {

                double distance =
                    distanceMetric.calculate(
                        point,
                        centroids.get(j)
                    );

                if (!Double.isFinite(distance) || distance < 0) {
                    throw new IllegalStateException(
                        "Distance must be finite and non-negative."
                    );
                }

                if (distance < minDistance) {
                    minDistance = distance;
                    nearestCluster = j;
                }
            }

            int localIndex = i - start;

            assignments[localIndex] = nearestCluster;

            clusterCounts[nearestCluster]++;

            for (int d = 0; d < dimensions; d++) {

                clusterSums[nearestCluster][d] +=
                    point.getCoordinate(d);
            }
        }

        return new PartialResult(
            start,
            assignments,
            clusterSums,
            clusterCounts
        );
    }

    private PartialResult mergeResults(
            PartialResult leftResult,
            PartialResult rightResult) {

        int[] leftAssignments =
            leftResult.getAssignments();

        int[] rightAssignments =
            rightResult.getAssignments();

        int[] mergedAssignments =
            new int[leftAssignments.length +
                    rightAssignments.length];

        System.arraycopy(
            leftAssignments,
            0,
            mergedAssignments,
            0,
            leftAssignments.length
        );

        System.arraycopy(
            rightAssignments,
            0,
            mergedAssignments,
            leftAssignments.length,
            rightAssignments.length
        );

        double[][] leftSums =
            leftResult.getClusterSums();

        double[][] rightSums =
            rightResult.getClusterSums();

        int[] leftCounts =
            leftResult.getClusterCounts();

        int[] rightCounts =
            rightResult.getClusterCounts();

        int k = centroids.size();
        int dimensions = leftSums[0].length;

        double[][] mergedSums =
            new double[k][dimensions];

        int[] mergedCounts = new int[k];

        for (int i = 0; i < k; i++) {

            mergedCounts[i] =
                leftCounts[i] + rightCounts[i];

            for (int d = 0; d < dimensions; d++) {

                mergedSums[i][d] =
                    leftSums[i][d] + rightSums[i][d];
            }
        }

        return new PartialResult(
            leftResult.getStartIndex(),
            mergedAssignments,
            mergedSums,
            mergedCounts
        );
    }
}

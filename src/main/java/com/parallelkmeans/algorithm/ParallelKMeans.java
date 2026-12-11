package com.parallelkmeans.algorithm;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ForkJoinPool;

import com.parallelkmeans.distance.DistanceMetric;
import com.parallelkmeans.model.Centroid;
import com.parallelkmeans.model.KMeansConfig;
import com.parallelkmeans.model.KMeansResult;
import com.parallelkmeans.model.PartialResult;
import com.parallelkmeans.model.Point;
import com.parallelkmeans.model.ReductionResult;
import com.parallelkmeans.parallel.ParallelAssignmentTask;
import com.parallelkmeans.parallel.ParallelReduction;
import com.parallelkmeans.model.ParallelConfig;

public class ParallelKMeans implements KMeans {

    private final ParallelConfig parallelConfig;

public ParallelKMeans(ParallelConfig parallelConfig) {
    if (parallelConfig == null) {
        throw new IllegalArgumentException("Parallel config cannot be null.");
    }
    this.parallelConfig = parallelConfig;
}
    @Override
    public KMeansResult fit(List<Point> points, List<Centroid> initialCentroids,
                            KMeansConfig config, DistanceMetric distanceMetric) {
        validate(points, initialCentroids, config, distanceMetric);

        List<Centroid> centroids = new ArrayList<>(initialCentroids);
        List<List<Centroid>> centroidHistory = new ArrayList<>();
        List<int[]> assignmentHistory = new ArrayList<>();
        List<Long> iterationTimes = new ArrayList<>();
       ForkJoinPool pool = new ForkJoinPool(parallelConfig.getEffectiveThreads());

        try {
            // أول توزيع للنقط
            ReductionResult current = assign(pool, points, centroids, distanceMetric);
            if (config.isRecordHistory()) {
                centroidHistory.add(new ArrayList<>(centroids));
                assignmentHistory.add(current.getAssignments());
            }

            int iterations = 0;
            double maxMovement;
            long totalStart = System.nanoTime();

            do {
                long iterationStart = System.nanoTime();

                // 1) حرّك المراكز
                List<Centroid> newCentroids = updateCentroids(centroids, current);
                // 2) أكبر مسافة اتحركها أي مركز
                maxMovement = maxMovement(centroids, newCentroids, distanceMetric);
                centroids = newCentroids;
                iterations++;
                // 3) وزّع النقط من جديد بالتوازي
                current = assign(pool, points, centroids, distanceMetric);

                if (config.isRecordHistory()) {
                    centroidHistory.add(new ArrayList<>(centroids));
                    assignmentHistory.add(current.getAssignments());
                }
                iterationTimes.add(System.nanoTime() - iterationStart);
            } while (maxMovement > config.getTolerance()
                    && iterations < config.getMaxIterations());

            long totalTime = System.nanoTime() - totalStart;
            int[] assignments = current.getAssignments();
            double sse = calculateSse(points, centroids, assignments, distanceMetric);

            // لو مفيش history الليستين بيبقوا فاضيين والـ KMeansResult بيقبل ده
            return new KMeansResult(centroids, assignments, iterations, sse,
                    totalTime, iterationTimes, centroidHistory, assignmentHistory);
        } finally {
            pool.shutdown();
        }
    }

    private ReductionResult assign(ForkJoinPool pool, List<Point> points,
                                   List<Centroid> centroids, DistanceMetric metric) {
               PartialResult result = pool.invoke(
                new ParallelAssignmentTask(points, centroids, metric, 0, points.size(),
                        parallelConfig.getChunkThreshold()));
        return ParallelReduction.reduce(List.of(result), points.size());
    }

    private List<Centroid> updateCentroids(List<Centroid> old, ReductionResult result) {
        double[][] sums = result.getClusterSums();
        int[] counts = result.getClusterCounts();
        List<Centroid> updated = new ArrayList<>();

        for (int c = 0; c < old.size(); c++) {
            if (counts[c] == 0) {
                updated.add(old.get(c)); // cluster فاضي: نسيب مركزه القديم
                continue;
            }
            double[] mean = new double[sums[c].length];
            for (int d = 0; d < mean.length; d++) {
                mean[d] = sums[c][d] / counts[c];
            }
            updated.add(new Centroid(mean));
        }
        return updated;
    }

    private double maxMovement(List<Centroid> old, List<Centroid> updated,
                               DistanceMetric metric) {
        double max = 0.0;
        for (int i = 0; i < old.size(); i++) {
            double movement = metric.calculate(
                    new Point(old.get(i).getCoordinates()), updated.get(i));
            max = Math.max(max, movement);
        }
        return max;
    }

    private double calculateSse(List<Point> points, List<Centroid> centroids,
                                int[] assignments, DistanceMetric metric) {
        double sse = 0.0;
        for (int i = 0; i < points.size(); i++) {
            double distance = metric.calculate(points.get(i), centroids.get(assignments[i]));
            sse += distance * distance;
        }
        return sse;
    }

    private void validate(List<Point> points, List<Centroid> centroids,
                          KMeansConfig config, DistanceMetric metric) {
        if (points == null || points.isEmpty() || centroids == null
                || config == null || metric == null
                || centroids.size() != config.getK()) {
            throw new IllegalArgumentException("Invalid K-Means input.");
        }
        if (points.get(0) == null) {
            throw new IllegalArgumentException("Points cannot contain null.");
        }
        int dimensions = points.get(0).getDimensions();
        for (Point p : points) {
            if (p == null || p.getDimensions() != dimensions) {
                throw new IllegalArgumentException("Invalid point.");
            }
        }
        for (Centroid c : centroids) {
            if (c == null || c.getDimensions() != dimensions) {
                throw new IllegalArgumentException("Invalid centroid.");
            }
        }
    }
}
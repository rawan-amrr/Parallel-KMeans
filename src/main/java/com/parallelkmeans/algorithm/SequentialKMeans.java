package com.parallelkmeans.algorithm;
import java.util.List;
import java.util.ArrayList;
import com.parallelkmeans.model.Point;
import com.parallelkmeans.model.Centroid;
import com.parallelkmeans.model.KMeansConfig;
import com.parallelkmeans.model.KMeansResult;
import com.parallelkmeans.distance.DistanceMetric;

public class SequentialKMeans implements KMeans {
    @Override
    public KMeansResult fit(List<Point> points,List<Centroid> initialCentroids,KMeansConfig config,DistanceMetric distanceMetric) {
    if (points == null || points.isEmpty()) {
        throw new IllegalArgumentException("Points list cannot be null or empty.");
    }
    if (initialCentroids == null || initialCentroids.isEmpty()) {
        throw new IllegalArgumentException("Initial centroids cannot be null or empty.");
    }
    if (config == null) {
        throw new IllegalArgumentException("Config cannot be null.");
    }
    if (distanceMetric == null) {
        throw new IllegalArgumentException("Distance metric cannot be null.");
    }
    if (initialCentroids.size() != config.getK()) {
        throw new IllegalArgumentException("Number of initial centroids must equal K.");
    }
    if (points.get(0) == null) {
    throw new IllegalArgumentException("Points cannot contain null values.");
    }
    int dimensions = points.get(0).getDimensions();
    for (Point point : points) {
        if (point == null || point.getDimensions() != dimensions) {
            throw new IllegalArgumentException("All points must have the same dimensions.");
        }
    }

    for (Centroid centroid : initialCentroids) {
        if (centroid == null || centroid.getDimensions() != dimensions) {
            throw new IllegalArgumentException(
                    "All centroids must have the same dimensions as the points."
            );
        }
    }

    List<Centroid> centroids = new ArrayList<>();
    for (Centroid centroid : initialCentroids) {
        centroids.add(new Centroid(centroid.getCoordinates()));
    }
    int k = config.getK();
    int[] assignments = assignPointsToClusters(
            points, centroids, distanceMetric
    );
    List<List<Centroid>> centroidHistory = new ArrayList<>();
    List<int[]> assignmentHistory = new ArrayList<>();
    if (config.isRecordHistory()) {
        centroidHistory.add(new ArrayList<>(centroids));
        assignmentHistory.add(assignments.clone());
    }
    int iterations = 0;
    double maxMovement;
    List<Long> iterationTimesNanos = new ArrayList<>();
    long totalStart = System.nanoTime();
    do {
        long iterStart = System.nanoTime();
        double[][] clusterSums = new double[k][dimensions];
        int[] clusterCounts = new int[k];
        calculateClusterSumsAndCounts(points, assignments, clusterSums, clusterCounts);
        List<Centroid> newCentroids = calculateNewCentroids(centroids, clusterSums, clusterCounts);
        maxMovement = calculateMaxMovement(centroids, newCentroids, distanceMetric);
        centroids = newCentroids;
        iterations++;
        assignments = assignPointsToClusters(points, centroids, distanceMetric);
        if (config.isRecordHistory()) {
            centroidHistory.add(new ArrayList<>(centroids));
            assignmentHistory.add(assignments.clone());
        }
        iterationTimesNanos.add(System.nanoTime() - iterStart);
    } while (maxMovement > config.getTolerance()&& iterations < config.getMaxIterations());
    long totalNanos = System.nanoTime() - totalStart;
    double sse = calculateSSE(points, centroids, assignments, distanceMetric);
    if (config.isRecordHistory()) {
        return new KMeansResult(
                centroids,
                assignments,
                iterations,
                sse,
                totalNanos,
                iterationTimesNanos,
                centroidHistory,
                assignmentHistory
        );
    }

    return new KMeansResult(
            centroids,
            assignments,
            iterations,
            sse,
            totalNanos,
            iterationTimesNanos
    );
}
    private int[] assignPointsToClusters(List<Point> points,List<Centroid> centroids,DistanceMetric distanceMetric) {
        int[] assignments = new int[points.size()];
        for (int i = 0; i < points.size(); i++) {
            Point point = points.get(i);
            double minDistance = Double.POSITIVE_INFINITY;
            int nearestCluster = 0;
            for (int j = 0; j < centroids.size(); j++) {
                double distance = distanceMetric.calculate(point, centroids.get(j));
                if (distance < minDistance) {
                    minDistance = distance;
                    nearestCluster = j;
                }
            }
            assignments[i] = nearestCluster;
        }
        return assignments;
    }
    
private void calculateClusterSumsAndCounts(List<Point> points,int[] assignments,double[][] clusterSums,int[] clusterCounts) {
    int dimensions = points.get(0).getDimensions();
    for (int i = 0; i < points.size(); i++) {
        Point point = points.get(i);
        int clusterIndex = assignments[i];
        clusterCounts[clusterIndex]++;
        for (int d = 0; d < dimensions; d++) {
            clusterSums[clusterIndex][d] += point.getCoordinate(d);
        }
    }
}

private List<Centroid> calculateNewCentroids(List<Centroid> oldCentroids,double[][] clusterSums,int[] clusterCounts) {
    List<Centroid> newCentroids = new ArrayList<>();
    int dimensions = oldCentroids.get(0).getDimensions();
    for (int j = 0; j < oldCentroids.size(); j++) {
        if (clusterCounts[j] == 0) {
            newCentroids.add(oldCentroids.get(j));
            continue;
        }
        double[] newCoordinates = new double[dimensions];
        for (int d = 0; d < dimensions; d++) {
            newCoordinates[d] =clusterSums[j][d] / clusterCounts[j];
        }
        newCentroids.add(new Centroid(newCoordinates));
    }
    return newCentroids;
}

private double calculateMaxMovement(List<Centroid> oldCentroids,List<Centroid> newCentroids,DistanceMetric distanceMetric) {
    double maxMovement = 0.0;
    for (int i = 0; i < oldCentroids.size(); i++) {
        double movement = distanceMetric.calculate(
                new Point(oldCentroids.get(i).getCoordinates()),
                newCentroids.get(i)
        );
        if (movement > maxMovement) {
            maxMovement = movement;
        }
    }
    return maxMovement;
}

private double calculateSSE(List<Point> points,List<Centroid> centroids,int[] assignments,DistanceMetric distanceMetric) {
    double sse = 0.0;
    for (int i = 0; i < points.size(); i++) {
        Point point = points.get(i);
        int clusterIndex = assignments[i];
        Centroid assignedCentroid = centroids.get(clusterIndex);
        double distance = distanceMetric.calculate(point,assignedCentroid);
        sse += distance * distance;
    }
    return sse;
}
}

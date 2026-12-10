package com.parallelkmeans.experiments;

import com.parallelkmeans.algorithm.KMeans;
import com.parallelkmeans.algorithm.ParallelKMeans;
import com.parallelkmeans.algorithm.SequentialKMeans;
import com.parallelkmeans.data.BenchmarkDatasets;
import com.parallelkmeans.distance.DistanceMetric;
import com.parallelkmeans.distance.EuclideanDistance;
import com.parallelkmeans.initialization.InitializationStrategy;
import com.parallelkmeans.initialization.RandomInitialization;
import com.parallelkmeans.model.Centroid;
import com.parallelkmeans.model.KMeansConfig;
import com.parallelkmeans.model.KMeansResult;
import com.parallelkmeans.model.ParallelConfig;
import com.parallelkmeans.model.Point;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.List;
import java.util.Locale;

public class Benchmark {

    private static final int WARMUP_RUNS = 2;
    private static final int MEASURED_RUNS = 5;
    private static final int MAX_ITERATIONS = 50;
    private static final double TOLERANCE = 1e-4;
    private static final int DEFAULT_CHUNK_THRESHOLD = 1000;
    private static final List<Integer> THREAD_COUNTS = List.of(1, 2, 4, 8);

    public static void main(String[] args) throws IOException {
        Path outputPath = Path.of("results", "benchmarks.csv");
        runAllBenchmarks(outputPath);
    }

    public static void runAllBenchmarks(Path outputCsvPath) throws IOException {
        DistanceMetric metric = new EuclideanDistance();
        InitializationStrategy initializer = new RandomInitialization();
        KMeans sequentialSolver = new SequentialKMeans();

        Path parent = outputCsvPath.toAbsolutePath().getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }

        try (BufferedWriter writer = Files.newBufferedWriter(
                outputCsvPath,
                StandardOpenOption.CREATE,
                StandardOpenOption.TRUNCATE_EXISTING,
                StandardOpenOption.WRITE)) {

            writer.write(
                    "DatasetSize,Dimensions,K,Threads,ChunkThreshold,Runs,"
                            + "SequentialAvgMs,ParallelAvgMs,Speedup,"
                            + "SequentialSSE,ParallelSSE,Iterations"
            );
            writer.newLine();

            for (int size : BenchmarkDatasets.SIZES) {
                List<Point> dataset = BenchmarkDatasets.create(size);

                for (int k : BenchmarkDatasets.K_VALUES) {
                    if (k > dataset.size()) {
                        continue;
                    }

                    List<Centroid> initialCentroids = initializer.initialize(
                            dataset,
                            k,
                            BenchmarkDatasets.SEED
                    );

                    KMeansConfig config = new KMeansConfig(
                            k,
                            MAX_ITERATIONS,
                            TOLERANCE,
                            BenchmarkDatasets.SEED
                    );

                    double seqAvgMs = measureAverageMillis(
                            sequentialSolver,
                            dataset,
                            initialCentroids,
                            config,
                            metric
                    );

                    KMeansResult seqSampleResult = sequentialSolver.fit(
                            dataset,
                            initialCentroids,
                            config,
                            metric
                    );

                    for (int threads : THREAD_COUNTS) {
                        ParallelConfig parallelConfig = new ParallelConfig(
                                threads,
                                DEFAULT_CHUNK_THRESHOLD
                        );
                        KMeans parallelSolver = new ParallelKMeans(parallelConfig);

                        double parAvgMs = measureAverageMillis(
                                parallelSolver,
                                dataset,
                                initialCentroids,
                                config,
                                metric
                        );

                        KMeansResult parSampleResult = parallelSolver.fit(
                                dataset,
                                initialCentroids,
                                config,
                                metric
                        );

                        double speedup = (parAvgMs > 0.0) ? (seqAvgMs / parAvgMs) : 0.0;

                        String row = String.format(
                                Locale.US,
                                "%d,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.6f,%.6f,%d",
                                size,
                                BenchmarkDatasets.DIMENSIONS,
                                k,
                                threads,
                                DEFAULT_CHUNK_THRESHOLD,
                                MEASURED_RUNS,
                                seqAvgMs,
                                parAvgMs,
                                speedup,
                                seqSampleResult.getSse(),
                                parSampleResult.getSse(),
                                parSampleResult.getIterations()
                        );

                        writer.write(row);
                        writer.newLine();
                        System.out.println(row);
                    }
                }
            }
        }
    }

    private static double measureAverageMillis(
            KMeans algorithm,
            List<Point> points,
            List<Centroid> initialCentroids,
            KMeansConfig config,
            DistanceMetric metric) {

        for (int w = 0; w < WARMUP_RUNS; w++) {
            algorithm.fit(points, initialCentroids, config, metric);
        }

        long totalNanos = 0L;
        for (int r = 0; r < MEASURED_RUNS; r++) {
            long start = System.nanoTime();
            algorithm.fit(points, initialCentroids, config, metric);
            long end = System.nanoTime();
            totalNanos += (end - start);
        }

        return (totalNanos / 1_000_000.0) / MEASURED_RUNS;
    }
}

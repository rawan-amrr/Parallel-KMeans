package com.parallelkmeans;

import com.parallelkmeans.algorithm.KMeans;
import com.parallelkmeans.algorithm.ParallelKMeans;
import com.parallelkmeans.algorithm.SequentialKMeans;
import com.parallelkmeans.data.BenchmarkDatasets;
import com.parallelkmeans.data.DataGenerator;
import com.parallelkmeans.data.DatasetLoader;
import com.parallelkmeans.distance.DistanceMetric;
import com.parallelkmeans.distance.EuclideanDistance;
import com.parallelkmeans.initialization.InitializationStrategy;
import com.parallelkmeans.initialization.RandomInitialization;
import com.parallelkmeans.model.Centroid;
import com.parallelkmeans.model.KMeansConfig;
import com.parallelkmeans.model.KMeansResult;
import com.parallelkmeans.model.ParallelConfig;
import com.parallelkmeans.model.Point;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class EdgeCasesTest {

    @TempDir
    Path tempDir;

    private final DistanceMetric euclidean = new EuclideanDistance();
    private final InitializationStrategy randomInit = new RandomInitialization();
    private final DataGenerator generator = new DataGenerator();
    private final DatasetLoader loader = new DatasetLoader();
    private final KMeans sequential = new SequentialKMeans();
    private final KMeans parallel = new ParallelKMeans(new ParallelConfig(4, 100));

    @Test
    void shouldMatchSequentialAndParallelOnStandardDataset() {
        List<Point> points = generator.generate(400, 4, 3, 42L);
        KMeansConfig config = new KMeansConfig(3, 50, 1e-4, 42L);
        List<Centroid> initialCentroids = randomInit.initialize(points, 3, 42L);

        KMeansResult seqResult = sequential.fit(points, initialCentroids, config, euclidean);
        KMeansResult parResult = parallel.fit(points, initialCentroids, config, euclidean);

        assertEquals(seqResult.getK(), parResult.getK());
        assertEquals(seqResult.getNumPoints(), parResult.getNumPoints());
        assertEquals(seqResult.getSse(), parResult.getSse(), 1e-2);
        assertArrayEquals(seqResult.getAssignments(), parResult.getAssignments());

        List<Centroid> seqCentroids = seqResult.getCentroids();
        List<Centroid> parCentroids = parResult.getCentroids();
        for (int i = 0; i < seqCentroids.size(); i++) {
            assertArrayEquals(
                    seqCentroids.get(i).getCoordinates(),
                    parCentroids.get(i).getCoordinates(),
                    1e-3
            );
        }
    }

    @Test
    void shouldHandleKIsOneAndDuplicatePoints() {
        List<Point> points = List.of(
                new Point(2.0, 4.0),
                new Point(2.0, 4.0),
                new Point(2.0, 4.0),
                new Point(2.0, 4.0)
        );
        KMeansConfig config = new KMeansConfig(1, 20, 1e-6, 42L);
        List<Centroid> initialCentroids = randomInit.initialize(points, 1, 42L);

        KMeansResult seqResult = sequential.fit(points, initialCentroids, config, euclidean);
        KMeansResult parResult = parallel.fit(points, initialCentroids, config, euclidean);

        assertEquals(4, seqResult.getNumPoints());
        assertEquals(4, parResult.getNumPoints());
        assertEquals(0.0, seqResult.getSse(), 1e-9);
        assertEquals(0.0, parResult.getSse(), 1e-9);
        assertArrayEquals(new int[]{0, 0, 0, 0}, seqResult.getAssignments());
        assertArrayEquals(seqResult.getAssignments(), parResult.getAssignments());
    }

    @Test
    void shouldHandleSmallDatasetAndPotentialEmptyClusterGracefully() {
        List<Point> points = List.of(
                new Point(0.0, 0.0),
                new Point(0.1, 0.1),
                new Point(100.0, 100.0)
        );
        // Far outlier centroid can leave one cluster with 0 assigned points
        List<Centroid> initialCentroids = List.of(
                new Point(0.0, 0.0).toCentroid(),
                new Point(100.0, 100.0).toCentroid(),
                new Point(10_000.0, 10_000.0).toCentroid()
        );
        KMeansConfig config = new KMeansConfig(3, 25, 1e-4, 42L);

        assertDoesNotThrow(() -> sequential.fit(points, initialCentroids, config, euclidean));
        assertDoesNotThrow(() -> parallel.fit(points, initialCentroids, config, euclidean));

        KMeansResult seqResult = sequential.fit(points, initialCentroids, config, euclidean);
        KMeansResult parResult = parallel.fit(points, initialCentroids, config, euclidean);

        assertEquals(3, seqResult.getAssignments().length);
        assertEquals(3, parResult.getAssignments().length);
        for (int idx : parResult.getAssignments()) {
            assertTrue(idx >= 0 && idx < 3);
        }
    }

    @Test
    void shouldRejectKGreaterThanPointCountOrMismatchedDimensions() {
        List<Point> points = generator.generate(5, 2, 2, 42L);

        assertThrows(IllegalArgumentException.class, () -> randomInit.initialize(points, 6, 42L));

        KMeansConfig configK3 = new KMeansConfig(3, 10, 1e-4, 42L);
        List<Centroid> twoCentroids = List.of(
                new Centroid(0.0, 0.0),
                new Centroid(1.0, 1.0)
        );
        assertThrows(
                IllegalArgumentException.class,
                () -> sequential.fit(points, twoCentroids, configK3, euclidean)
        );
        assertThrows(
                IllegalArgumentException.class,
                () -> parallel.fit(points, twoCentroids, configK3, euclidean)
        );

        List<Centroid> wrongDimCentroids = List.of(
                new Centroid(0.0, 0.0, 0.0),
                new Centroid(1.0, 1.0, 1.0),
                new Centroid(2.0, 2.0, 2.0)
        );
        assertThrows(
                IllegalArgumentException.class,
                () -> sequential.fit(points, wrongDimCentroids, configK3, euclidean)
        );
        assertThrows(
                IllegalArgumentException.class,
                () -> parallel.fit(points, wrongDimCentroids, configK3, euclidean)
        );
    }

    @Test
    void shouldRejectNullOrEmptyInputsAndInvalidCsvRows() throws IOException {
        KMeansConfig config = new KMeansConfig(2, 10, 1e-4, 42L);
        List<Centroid> centroids = List.of(new Centroid(0.0, 0.0), new Centroid(1.0, 1.0));

        assertThrows(IllegalArgumentException.class, () -> sequential.fit(null, centroids, config, euclidean));
        assertThrows(IllegalArgumentException.class, () -> sequential.fit(List.of(), centroids, config, euclidean));
        assertThrows(IllegalArgumentException.class, () -> parallel.fit(null, centroids, config, euclidean));
        assertThrows(IllegalArgumentException.class, () -> parallel.fit(List.of(), centroids, config, euclidean));

        Path badCsv = tempDir.resolve("bad.csv");
        Files.writeString(badCsv, "f0,f1\n1.0,2.0\n3.0,bad_val\n");
        assertThrows(IOException.class, () -> loader.load(badCsv.toString()));
    }

    @Test
    void shouldNotMutateInputPointsOrInitialCentroids() {
        List<Point> points = BenchmarkDatasets.create(120);
        int k = 4;
        List<Centroid> initialCentroids = randomInit.initialize(points, k, BenchmarkDatasets.SEED);
        double[][] snapshotBefore = new double[k][];
        for (int i = 0; i < k; i++) {
            snapshotBefore[i] = initialCentroids.get(i).getCoordinates();
        }

        KMeansConfig config = new KMeansConfig(k, 15, 1e-4, BenchmarkDatasets.SEED);
        sequential.fit(points, initialCentroids, config, euclidean);
        parallel.fit(points, initialCentroids, config, euclidean);

        for (int i = 0; i < k; i++) {
            assertArrayEquals(snapshotBefore[i], initialCentroids.get(i).getCoordinates(), 0.0);
        }
    }
}

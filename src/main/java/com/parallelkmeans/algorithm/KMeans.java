
package com.parallelkmeans.algorithm;

import java.util.List;

import com.parallelkmeans.model.Point;
import com.parallelkmeans.model.Centroid;
import com.parallelkmeans.model.KMeansConfig;
import com.parallelkmeans.model.KMeansResult;
import com.parallelkmeans.distance.DistanceMetric;


public interface KMeans {

 
    KMeansResult fit(
        List<Point> points,
        List<Centroid> initialCentroids,
        KMeansConfig config,
        DistanceMetric distanceMetric
    );
}

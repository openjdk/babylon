/*
 * Copyright (c) 2026, Oracle and/or its affiliates. All rights reserved.
 * DO NOT ALTER OR REMOVE COPYRIGHT NOTICES OR THIS FILE HEADER.
 *
 * This code is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License version 2 only, as
 * published by the Free Software Foundation.  Oracle designates this
 * particular file as subject to the "Classpath" exception as provided
 * by Oracle in the LICENSE file that accompanied this code.
 *
 * This code is distributed in the hope that it will be useful, but WITHOUT
 * ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
 * FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
 * version 2 for more details (a copy is included in the LICENSE file that
 * accompanied this code).
 *
 * You should have received a copy of the GNU General Public License version
 * 2 along with this work; if not, write to the Free Software Foundation,
 * Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * Please contact Oracle, 500 Oracle Parkway, Redwood Shores, CA 94065 USA
 * or visit www.oracle.com if you need additional information or have any
 * questions.
 */
package hat.test;

import hat.Accelerator;
import hat.Accelerator.Compute;
import hat.ComputeContext;
import hat.DType;
import hat.NDRange;
import hat.RoundingMode;
import hat.backend.Backend;
import hat.buffer.Tensor;
import hat.buffer.Tensor2DF32;
import hat.buffer.TensorF16;
import hat.buffer.TensorF32;
import hat.test.annotation.HatTest;
import hat.test.engine.TestUtils;
import hat.test.exceptions.HATAsserts;
import hat.types.F16;
import hat.types.Tile;
import jdk.incubator.code.Reflect;

import java.lang.invoke.MethodHandles;
import java.util.Random;
import java.util.stream.IntStream;

import static hat.TileContext.BIDX;
import static hat.TileContext.axes;
import static hat.TileContext.gather;
import static hat.TileContext.index;
import static hat.TileContext.indices;
import static hat.TileContext.load;
import static hat.TileContext.scatter;
import static hat.TileContext.shape;
import static hat.TileContext.store;
import static hat.TileContext.where;
import static hat.test.TestTileAPI.initRandom;
import static hat.test.TestTileAPI.initRandomRange;
import static hat.types.Tile.add;
import static hat.types.Tile.arange;
import static hat.types.Tile.exp;
import static hat.types.Tile.exp2;
import static hat.types.Tile.full;
import static hat.types.Tile.greaterThan;
import static hat.types.Tile.lessThan;
import static hat.types.Tile.log;
import static hat.types.Tile.log2;
import static hat.types.Tile.max;
import static hat.types.Tile.maximum;
import static hat.types.Tile.min;
import static hat.types.Tile.minimum;
import static hat.types.Tile.mul;
import static hat.types.Tile.numTiles;
import static hat.types.Tile.reshape;
import static hat.types.Tile.rsqrt;
import static hat.types.Tile.sqrt;
import static hat.types.Tile.sub;
import static hat.types.Tile.sum;
import static hat.types.Tile.truediv;

public class TestTileArithmetic {

    @Reflect
    public static void testMax(Tensor m, Tensor result) {
        // Calculate the max values per row from an input 2D tensor.
        final int bidx = BIDX();
        // shapes, 2x4
        var tile = load(m, index(bidx, 0), shape(2, 4));

        // output shape: 2x1 since keepDims is set to true
        var max = max(tile, axes(1), true);

        // store the result per row of the output tensor
        store(result, index(bidx, 0), max);
    }

    @Reflect
    public static void testMax(ComputeContext computeContext, Tensor2DF32 m, Tensor2DF32 output) {
        final int rowsPerTile = 2;
        computeContext.dispatchTile(NDRange.of1D(m.m(), rowsPerTile), () -> testMax(m, output));
    }

    @HatTest
    public void testTile01() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);

        final int size = 4;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        initRandom(input);

        // Compute max value per row
        accelerator.compute((@Reflect Compute) computeContext -> testMax(computeContext, input, output));

        for (int i = 0; i < size; i++) {
            float max = Float.MIN_VALUE;
            for (int j = 0; j < size; j++) {
                max = Math.max(max, input.array(i * size + j));
            }
            HATAsserts.assertEquals(max, output.array(i), 0.001f);
        }
    }

    @Reflect
    public static void testMax2(Tensor m, Tensor result, final int tileSize) {
        // Calculate the max values per row from an input 2D tensor.
        final int bidx = BIDX();
        final int numCols = numTiles(m, 1, shape(tileSize, tileSize));

        // Load the first tile
        var tile = load(m, index(bidx, 0), shape(tileSize, tileSize));

        // Compute the max for the first tile
        var max = max(tile, axes(1), true);

        // Reduction of all tiles within the row
        for (int i = 1; i < numCols; i++) {
            tile = load(m, index(bidx, i), shape(16, 16));
            var tempMax = max(tile, axes(1), true);
            max = maximum(max, tempMax);
        }

        // store the result per row of the output tensor
        store(result, index(bidx, 0), max);
    }

    @Reflect
    public static void testMax2(ComputeContext computeContext, Tensor2DF32 m, Tensor2DF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(m.m(), tileSize), () -> testMax2(m, output, tileSize));
    }

    @HatTest
    public void testTile02() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);

        final int size = 1024;
        final int size2 = 512;
        final int tileSize = 16;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size2);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        initRandom(input);

        // Compute max value per row
        accelerator.compute((@Reflect Compute) computeContext -> testMax2(computeContext, input, output, tileSize));

        for (int i = 0; i < input.m(); i++) {
            float max = Float.MIN_VALUE;
            for (int j = 0; j < input.n(); j++) {
                max = Math.max(max, input.array(i * input.n() + j));
            }
            HATAsserts.assertEquals(max, output.array(i), 0.001f);
        }
    }

    @Reflect
    public static void testMax3(Tensor result) {
        // create a single tile of 8 elements
        var tile = arange(8);

        // reshape to 2x2x2
        Tile reshape = reshape(tile, shape(2, 2, 2));

        // Compute the max for axis 1, 2 -> output shape (2, 1, 1)
        Tile max = max(reshape, axes(1, 2), false);

        // Transform from INT -> Float
        Tile r = max.asType(DType.FLOAT);

        // Store the result
        store(result, 0, r);
    }

    @Reflect
    public static void testMax3(ComputeContext computeContext, TensorF32 output) {
        computeContext.dispatchTile(NDRange.of1D(1, 1), () -> testMax3(output));
    }

    @HatTest
    public void testTile03() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 2;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> testMax3(computeContext, output));
        HATAsserts.assertEquals(3, output.array(0), 0.0001f);
        HATAsserts.assertEquals(7, output.array(1), 0.0001f);
    }

    @Reflect
    public static void testMax4(Tensor result) {
        // create a single tile of 8 elements
        var tile = arange(8);

        // reshape to 2x4
        Tile reshape = reshape(tile, shape(2, 4));

        // max the whole tile -> Shape: 1
        Tile max = max(reshape);

        // Transform from INT -> Float
        Tile r = max.asType(DType.FLOAT);

        // store the result
        store(result, 0, r);
    }

    @Reflect
    public static void testMax4(ComputeContext computeContext, TensorF32 output) {
        computeContext.dispatchTile(NDRange.of1D(1, 1), () -> testMax4(output));
    }

    @HatTest
    public void testTile04() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 1;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> testMax4(computeContext, output));
        HATAsserts.assertEquals(7, output.array(0), 0.0001f);
    }

    @Reflect
    public static void testMax5(Tensor m, Tensor result) {
        // Calculate the max values per row from an input 2D tensor.
        final int bidx = BIDX();
        // shapes, 2x4
        var tile = load(m, index(bidx, 0), shape(2, 4));

        // output shape: 2x1 since keepDims is set to true
        var max = max(tile, 1, true);

        // store the result per row of the output tensor
        store(result, index(bidx, 0), max);
    }

    @Reflect
    public static void testMax5(ComputeContext computeContext, Tensor2DF32 m, Tensor2DF32 output) {
        final int rowsPerTile = 2;
        computeContext.dispatchTile(NDRange.of1D(m.m(), rowsPerTile), () -> testMax5(m, output));
    }

    @HatTest
    public void testTile05() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);

        final int size = 4;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        initRandom(input);

        // Compute max value per row
        accelerator.compute((@Reflect Compute) computeContext -> testMax5(computeContext, input, output));

        for (int i = 0; i < size; i++) {
            float max = Float.MIN_VALUE;
            for (int j = 0; j < size; j++) {
                max = Math.max(max, input.array(i * size + j));
            }
            HATAsserts.assertEquals(max, output.array(i), 0.001f);
        }
    }

    @Reflect
    public static void testMax6(Tensor m, Tensor result) {
        // This test must fail
        final int bidx = BIDX();
        var tile = load(m, index(bidx, 0), shape(2, 4));
        final var axes = axes(1);
        // Currently, we do not allow axes to be loaded from another variable.
        var max = max(tile, axes, true);
        store(result, index(bidx, 0), max);
    }

    @Reflect
    public static void testMax6(ComputeContext computeContext, Tensor2DF32 m, Tensor2DF32 output) {
        final int rowsPerTile = 2;
        computeContext.dispatchTile(NDRange.of1D(m.m(), rowsPerTile), () -> testMax6(m, output));
    }

    @HatTest
    public void testTile06() {
        // This is not a valid test, since we declare axes before the max call.
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 4;
        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        initRandom(input);
        try {
            accelerator.compute((@Reflect Compute) computeContext -> testMax6(computeContext, input, output));
            HATAsserts.assertTrue(false);
        } catch (RuntimeException e) {
            HATAsserts.assertTrue(e.getCause() instanceof IllegalStateException);
        }
    }

    @Reflect
    public static void testMin1(Tensor m, Tensor result) {
        // Calculate the min values per row from an input 2D tensor.
        final int bidx = BIDX();
        // shapes, 2x4
        var tile = load(m, index(bidx, 0), shape(2, 4));

        // output shape: 2x1 since keepDims is set to true
        var minValue = min(tile, axes(1), true);

        // store the result per row of the output tensor
        store(result, index(bidx, 0), minValue);
    }

    @Reflect
    public static void testMin1(ComputeContext computeContext, Tensor2DF32 m, Tensor2DF32 output) {
        final int rowsPerTile = 2;
        computeContext.dispatchTile(NDRange.of1D(m.m(), rowsPerTile), () -> testMin1(m, output));
    }

    @HatTest
    public void testTile07() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);

        final int size = 4;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        initRandom(input);

        // Compute the min value per row of the input 2D Tensor
        accelerator.compute((@Reflect Compute) computeContext -> testMin1(computeContext, input, output));

        for (int i = 0; i < size; i++) {
            float min = Float.MAX_VALUE;
            for (int j = 0; j < size; j++) {
                min = Math.min(min, input.array(i * size + j));
            }
            HATAsserts.assertEquals(min, output.array(i), 0.001f);
        }
    }

    @Reflect
    public static void testMin2(Tensor m, Tensor result, final int tileSize) {
        // Calculate the min values per row from an input 2D tensor.
        final int bidx = BIDX();
        final int numCols = numTiles(m, 1, shape(tileSize, tileSize));

        // Load the first tile
        var tile = load(m, index(bidx, 0), shape(tileSize, tileSize));

        // Compute the min for the first tile
        var min = min(tile, axes(1), true);

        // Reduction of all tiles within the row
        for (int i = 1; i < numCols; i++) {
            tile = load(m, index(bidx, i), shape(16, 16));
            var aux = min(tile, axes(1), true);
            min = minimum(min, aux);
        }

        // store the result per row of the output tensor
        store(result, index(bidx, 0), min);
    }

    @Reflect
    public static void testMin2(ComputeContext computeContext, Tensor2DF32 m, Tensor2DF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(m.m(), tileSize), () -> testMin2(m, output, tileSize));
    }

    @HatTest
    public void testTile08() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);

        final int size = 1024;
        final int size2 = 512;
        final int tileSize = 16;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size2);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        initRandom(input);

        // Compute max value per row
        accelerator.compute((@Reflect Compute) computeContext -> testMin2(computeContext, input, output, tileSize));

        for (int i = 0; i < input.m(); i++) {
            float minValue = Float.MAX_VALUE;
            for (int j = 0; j < input.n(); j++) {
                minValue = Math.min(minValue, input.array(i * input.n() + j));
            }
            HATAsserts.assertEquals(minValue, output.array(i), 0.001f);
        }
    }

    @Reflect
    public static void testMin3(Tensor result) {
        // create a single tile of 8 elements
        var tile = arange(8);

        // reshape to 2x2x2
        Tile reshape = reshape(tile, shape(2, 2, 2));

        // Compute the min for axis 1, 2 -> output shape (2,_)
        Tile minTile = min(reshape, axes(1, 2), false);

        // Transform from INT -> Float
        Tile r = minTile.asType(DType.FLOAT);

        // Store the result
        store(result, 0, r);
    }

    @Reflect
    public static void testMin3(ComputeContext computeContext, TensorF32 output) {
        computeContext.dispatchTile(NDRange.of1D(1, 1), () -> testMin3(output));
    }

    @HatTest
    public void testTile09() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 2;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> testMin3(computeContext, output));
        HATAsserts.assertEquals(0, output.array(0), 0.0001f);
        HATAsserts.assertEquals(4, output.array(1), 0.0001f);
    }

    @Reflect
    public static void testMin4(Tensor result) {
        // create a single tile of 8 elements
        var tile = arange(8);

        // reshape to 2x4
        Tile reshape = reshape(tile, shape(2, 4));

        // min for the whole tile -> Shape: 1
        Tile max = min(reshape);

        // Transform from INT -> Float
        Tile r = max.asType(DType.FLOAT);

        // store the result
        store(result, 0, r);
    }

    @Reflect
    public static void testMin4(ComputeContext computeContext, TensorF32 output) {
        computeContext.dispatchTile(NDRange.of1D(1, 1), () -> testMin4(output));
    }

    @HatTest
    public void testTile10() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 1;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> testMin4(computeContext, output));
        HATAsserts.assertEquals(0, output.array(0), 0.0001f);
    }

    @Reflect
    public static void testMin5(Tensor m, Tensor result) {
        // Calculate the min values per row from an input 2D tensor.
        final int bidx = BIDX();
        // shapes, 2x4
        var tile = load(m, index(bidx, 0), shape(2, 4));

        // output shape: 2x1 since keepDims is set to true
        var minTile = min(tile, 1, true);

        // store the result per row of the output tensor
        store(result, index(bidx, 0), minTile);
    }

    @Reflect
    public static void testMin5(ComputeContext computeContext, Tensor2DF32 m, Tensor2DF32 output) {
        final int rowsPerTile = 2;
        computeContext.dispatchTile(NDRange.of1D(m.m(), rowsPerTile), () -> testMin5(m, output));
    }

    @HatTest
    public void testTile11() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);

        final int size = 4;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        initRandom(input);

        // Compute max value per row
        accelerator.compute((@Reflect Compute) computeContext -> testMin5(computeContext, input, output));

        for (int i = 0; i < size; i++) {
            float minValue = Float.MAX_VALUE;
            for (int j = 0; j < size; j++) {
                minValue = Math.min(minValue, input.array(i * size + j));
            }
            HATAsserts.assertEquals(minValue, output.array(i), 0.001f);
        }
    }

    @Reflect
    public static void testSum1(Tensor m, Tensor result) {
        // compute the sum within a tile
        final int bidx = BIDX();
        // load a tile from first column with shape 2x4
        var tile = load(m, index(bidx, 0), shape(2, 4));
        // compute the sum
        var sumTile = sum(tile);
        // store the sum for each thread block
        store(result, bidx, sumTile);
    }

    @Reflect
    public static void testSum1(ComputeContext computeContext, Tensor2DF32 m, TensorF32 output, final int rowsPerTile) {
        computeContext.dispatchTile(NDRange.of1D(m.m(), rowsPerTile), () -> testSum1(m, output));
    }

    @HatTest
    public void testTile12() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);

        final int size = 4;
        final int rowsPerTile = 2;
        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size);
        TensorF32 output = TensorF32.create(accelerator, size);
        initRandom(input);

        // Compute the sum for a tile
        accelerator.compute((@Reflect Compute) computeContext -> testSum1(computeContext, input, output, rowsPerTile));

        final int numTiles = size / rowsPerTile;
        for (int i = 0; i < numTiles; i++) {
            float sum = 0.0f;
            int r = rowsPerTile * i;
            // compute sum within the tile (2x4)
            for (int j = r; j < rowsPerTile + r; j++) {
                for (int k = 0; k < 4; k++) {
                    sum += input.array(j * size + k);
                }
            }
            HATAsserts.assertEquals(sum, output.array(i), 0.001f);
        }
    }

    @Reflect
    public static void testSum2(Tensor m, Tensor result, final int tileSize) {
        // Calculate the sum per row from an input 2D tensor.
        final int bidx = BIDX();
        final int numCols = numTiles(m, 1, shape(tileSize, tileSize));

        // Load the first tile
        var tile = load(m, index(bidx, 0), shape(tileSize, tileSize));

        // Compute the min for the first tile
        var sum = sum(tile, axes(1), true);

        // Reduction of all tiles within the row
        for (int i = 1; i < numCols; i++) {
            tile = load(m, index(bidx, i), shape(16, 16));
            var aux = sum(tile, axes(1), true);
            sum = add(sum, aux);
        }

        // store the result per row of the output tensor
        store(result, index(bidx, 0), sum);
    }

    @Reflect
    public static void testSum2(ComputeContext computeContext, Tensor2DF32 m, Tensor2DF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(m.m(), tileSize), () -> testSum2(m, output, tileSize));
    }

    @HatTest
    public void testTile13() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);

        final int size = 1024;
        final int size2 = 512;
        final int tileSize = 16;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size2);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        initRandom(input);

        // Compute the sum value per row of an input tensor
        accelerator.compute((@Reflect Compute) computeContext -> testSum2(computeContext, input, output, tileSize));

        for (int i = 0; i < input.m(); i++) {
            float sumValue = 0.0f;
            for (int j = 0; j < input.n(); j++) {
                sumValue += input.array(i * input.n() + j);
            }
            HATAsserts.assertEquals(sumValue, output.array(i), 0.001f);
        }
    }

    @Reflect
    public static void testSum3(Tensor result) {
        // create a single tile of 8 elements
        var tile = arange(8);

        // reshape to 2x2x2
        // [[[0, 1], [2, 3]], [[4, 5], [6, 7]]]
        Tile reshape = reshape(tile, shape(2, 2, 2));

        // Compute the sum for axis 1, 2 -> output shape (2,)
        Tile minTile = sum(reshape, axes(1, 2), false);
        // [6, 22]

        // Transform from INT -> Float
        Tile r = minTile.asType(DType.FLOAT);

        // Store the result: reshape happens automatically
        store(result, 0, r);
    }

    @Reflect
    public static void testSum3(ComputeContext computeContext, TensorF32 output) {
        computeContext.dispatchTile(NDRange.of1D(1, 1), () -> testSum3(output));
    }

    @HatTest
    public void testTile14() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 2;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> testSum3(computeContext, output));
        HATAsserts.assertEquals(6, output.array(0), 0.0001f);
        HATAsserts.assertEquals(22, output.array(1), 0.0001f);
    }

    @Reflect
    public static void testExp1(Tensor result, final int tileSize) {
        var tile = full(shape(tileSize), 0.0f);
        var exp = exp(tile);
        store(result, 0, exp);
    }

    @Reflect
    public static void testExp1(ComputeContext computeContext, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(1, 1), () -> testExp1(output, tileSize));
    }

    @HatTest
    public void testTile48() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 16;
        final int tileSize = 16;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> testExp1(computeContext, output, tileSize));

        // We process only one tile in the parallel kernel for this test
        for (int i = 0; i < tileSize; i++) {
            HATAsserts.assertEquals(1.0f, output.array(i), 0.001f);
        }
    }

    @Reflect
    public static void testExp2(Tensor input, Tensor result, final int tileSize) {
        final int bidx = BIDX();
        var x = load(input, bidx, tileSize);
        var y = exp(x);
        store(result, bidx, y);
    }

    @Reflect
    public static void testExp2(ComputeContext computeContext, TensorF32 input, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(input.m(), tileSize), () -> testExp2(input, output, tileSize));
    }

    @HatTest
    public void testTile15() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 1024;
        final int tileSize = 16;
        TensorF32 input = TensorF32.create(accelerator, size);
        TensorF32 output = TensorF32.create(accelerator, size);
        initRandom(input);
        accelerator.compute((@Reflect Compute) computeContext -> testExp2(computeContext, input, output, tileSize));
        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals(Math.exp(input.array(i)), output.array(i), 0.001f);
        }
    }

    @Reflect
    public static void testEx3(Tensor input, Tensor result, final int tileSize) {
        final int bidx = BIDX();
        var x = load(input, bidx, tileSize);
        var y = exp2(x);
        store(result, bidx, y);
    }

    @Reflect
    public static void testEx3(ComputeContext computeContext, TensorF32 input, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(input.m(), tileSize), () -> testEx3(input, output, tileSize));
    }

    @HatTest
    public void testTile16() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 4096;
        final int tileSize = 16;
        TensorF32 input = TensorF32.create(accelerator, size);
        TensorF32 output = TensorF32.create(accelerator, size);
        initRandom(input);
        accelerator.compute((@Reflect Compute) computeContext -> testEx3(computeContext, input, output, tileSize));
        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals(Math.pow(2, input.array(i)), output.array(i), 0.001f);
        }
    }

    @Reflect
    public static void trueDiv1(Tensor result, final int tileSize) {
        final int bidx = BIDX();
        var tx = Tile.add(bidx * tileSize, arange(tileSize));
        var x = tx.asType(DType.FLOAT);
        var ty = full(shape(tileSize), 2);
        var div = truediv(x, ty);
        store(result, BIDX(), div);
    }

    @Reflect
    public static void trueDiv1(ComputeContext computeContext, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(output.m(), tileSize), () -> trueDiv1(output, tileSize));
    }

    @HatTest
    public void testTile17() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 512;
        final int tileSize = 16;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> trueDiv1(computeContext, output, tileSize));
        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals((i / 2.0f), output.array(i), 0.001f);
        }
    }

    // Example ported from the TileGym
    @Reflect
    public static void softmax(Tensor input, Tensor result, final int tileSize) {
        final int bidx = BIDX();
        Tile offsets = arange(tileSize);
        Tile validRange = lessThan(offsets, tileSize);
        Tile r = gather(input, indices(bidx, offsets), validRange, 0.0f);
        var row = r.asType(DType.FLOAT);

        var rowMax = max(row, 0, true);
        var numerator = exp(sub(row, rowMax));
        var denominator = sum(numerator, 0, true);

        var softmax = truediv(numerator, denominator);
        scatter(result, indices(bidx, offsets), softmax, validRange);
    }

    // Method extracted from FlashAttention sequential test
    public static void computeSoftmax(Tensor2DF32 input, Tensor2DF32 output) {
        for (int i = 0; i < input.m(); i++) {
            float max = Float.NEGATIVE_INFINITY;
            for (int j = 0; j < input.n(); j++) {
                max = Math.max(max, input.array((long) i * input.n() + j));
            }
            float sum = 0.0f;
            for (int j = 0; j < input.n(); j++) {
                sum += (float) Math.exp(input.array((long) i * input.n() + j) - max);
            }
            for (int j = 0; j < input.n(); j++) {
                float numerator = (float) Math.exp(input.array((long) i * input.n() + j) - max);
                float softmaxValue = numerator / sum;
                output.array((long) i * input.n() + j, softmaxValue);
            }
        }
    }

    @Reflect
    public static void softmax(ComputeContext computeContext, Tensor2DF32 input, Tensor2DF32 result, final int tileSize) {
        // We need to launch tileSize * input.m() threads. Each thread-block will compute a tile.
        computeContext.dispatchTile(NDRange.of1D(input.m() * tileSize, tileSize),
                () -> softmax(input, result, tileSize));
    }

    @HatTest
    public void testTile18() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 512;
        final int N = 16;
        final int tileSize = 16;
        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, N);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, N);
        initRandom(input);

        accelerator.compute((@Reflect Compute) computeContext -> softmax(computeContext, input, output, tileSize));

        Tensor2DF32 seq = Tensor2DF32.create(accelerator, size, N);
        computeSoftmax(input, seq);

        for (int i = 0; i < size; i++) {
            for (int j = 0; j < N; j++) {
                HATAsserts.assertEquals(seq.array(i * N + j), output.array(i * N + j), 0.001f);
            }
        }
    }

    @Reflect
    public static void where1(Tensor inputA, Tensor inputB, Tensor result, final int tileSize) {
        var tx = load(inputA, BIDX(), tileSize);
        var ty = load(inputB, BIDX(), tileSize);

        // computes input tile X > 10
        var condition = greaterThan(tx, 10.0f);

        // if input values are > 10 set the values in ty, otherwise, tx
        var r = where(condition, ty, tx);

        store(result, BIDX(), r);
    }

    @Reflect
    public static void where1(ComputeContext computeContext, TensorF32 inputA, TensorF32 inputB, TensorF32 result, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(inputA.m(), tileSize), () -> where1(inputA, inputB, result, tileSize));
    }

    @HatTest
    public void testTile19() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 2048;
        final int tileSize = 16;
        TensorF32 inputA = TensorF32.create(accelerator, size);
        TensorF32 inputB = TensorF32.create(accelerator, size);
        initRandomRange(inputA, 11.0f, 100.0f);
        initRandomRange(inputB, -100.0f, 0.0f);

        TensorF32 output = TensorF32.create(accelerator, size);

        accelerator.compute((@Reflect Compute) computeContext -> where1(computeContext, inputA, inputB, output, tileSize));

        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals(inputB.array(i), output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile20() {
        // Where check with split half/half within the same tensor
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 8192;
        final int tileSize = 128;
        TensorF32 inputA = TensorF32.create(accelerator, size);
        TensorF32 inputB = TensorF32.create(accelerator, size);
        TensorF32 output = TensorF32.create(accelerator, size);

        // Let's do half tensor below 10 and half above
        Random r = new Random();
        for (int i = 0; i < size; i++) {

            float f;
            if (i < size / 2) {
                f = r.nextFloat(0, 10);
            } else {
                f = r.nextFloat(10, 100);
            }

            inputA.array(i, f);
            inputB.array(i, 50);
        }

        accelerator.compute((@Reflect Compute) computeContext -> where1(computeContext, inputA, inputB, output, tileSize));

        for (int i = 0; i < size; i++) {
            float actual = inputB.array(i);
            if (i < size / 2) {
                actual = inputA.array(i);
            }
            HATAsserts.assertEquals(actual, output.array(i), 0.001f);
        }
    }

    @Reflect
    public static void vectorMulTile(Tensor inputA, Tensor inputB, Tensor output, final int tileSize) {
        final var pid = BIDX();
        var tileA = load(inputA, pid, tileSize);
        var tileB = load(inputB, pid, tileSize);
        var result = mul(tileA, tileB);
        store(output, pid, result);
    }

    @Reflect
    public static void vectorMulTile(ComputeContext computeContext, TensorF16 inputA, TensorF16 inputB, TensorF16 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(inputA.m(), tileSize), () -> vectorMulTile(inputA, inputB, output, tileSize));
    }

    @HatTest
    public void testTile21() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = Math.powExact(2, 18);
        final int tileSize = 128;
        TensorF16 inputA = TensorF16.create(accelerator, size);
        TensorF16 inputB = TensorF16.create(accelerator, size);
        TensorF16 result = TensorF16.create(accelerator, size);

        // Fill data
        Random r = new Random(71);
        for (int i = 0; i < size; i++) {
            inputA.array(i, F16.floatToF16(r.nextFloat()).value());
            inputB.array(i, F16.floatToF16(r.nextFloat()).value());
        }

        accelerator.compute((@Reflect Compute) computeContext -> vectorMulTile(computeContext, inputA, inputB, result, tileSize));

        IntStream.range(0, size).forEach(i -> {
            var a = Float.float16ToFloat(inputA.array(i));
            var b = Float.float16ToFloat(inputB.array(i));
            HATAsserts.assertEquals(a * b, Float.float16ToFloat(result.array(i)), 0.001f);
        });
    }

    @Reflect
    public static void vectorSqrt(Tensor inputA, Tensor output, final int tileSize) {
        final var pid = BIDX();
        var tileA = load(inputA, pid, tileSize);
        var result = sqrt(tileA);
        store(output, pid, result);
    }

    @Reflect
    public static void vectorSqrt(ComputeContext computeContext, TensorF16 inputA, TensorF16 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(inputA.m(), tileSize), () -> vectorSqrt(inputA, output, tileSize));
    }

    @HatTest
    public void testTile22() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = Math.powExact(2, 10);
        final int tileSize = 128;
        TensorF16 inputA = TensorF16.create(accelerator, size);
        TensorF16 result = TensorF16.create(accelerator, size);

        // Fill data
        Random r = new Random(71);
        for (int i = 0; i < size; i++) {
            inputA.array(i, F16.floatToF16(r.nextFloat()).value());
        }

        accelerator.compute((@Reflect Compute) computeContext -> vectorSqrt(computeContext, inputA, result, tileSize));

        IntStream.range(0, size).forEach(i -> {
            var a = Float.float16ToFloat(inputA.array(i));
            HATAsserts.assertEquals(Math.sqrt(a), Float.float16ToFloat(result.array(i)), 0.001f);
        });
    }

    @Reflect
    public static void vectorRsqrt(Tensor inputA, Tensor output, final int tileSize) {
        final var pid = BIDX();
        var tileA = load(inputA, pid, tileSize);
        var result = rsqrt(tileA);
        store(output, pid, result);
    }

    @Reflect
    public static void vectorRsqrt(ComputeContext computeContext, TensorF16 inputA, TensorF16 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(inputA.m(), tileSize), () -> vectorRsqrt(inputA, output, tileSize));
    }

    @HatTest
    public void testTile23() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = Math.powExact(2, 10);
        final int tileSize = 128;
        TensorF16 inputA = TensorF16.create(accelerator, size);
        TensorF16 result = TensorF16.create(accelerator, size);

        // Fill data
        Random r = new Random(71);
        for (int i = 0; i < size; i++) {
            inputA.array(i, F16.floatToF16(r.nextFloat()).value());
        }

        accelerator.compute((@Reflect Compute) computeContext -> vectorRsqrt(computeContext, inputA, result, tileSize));

        IntStream.range(0, size).forEach(i -> {
            var a = Float.float16ToFloat(inputA.array(i));
            var f = Float.floatToFloat16(1/ (float)Math.sqrt(a));
            HATAsserts.assertEquals((f), result.array(i), 0.01f);
        });
    }

    @Reflect
    public static void vectorLog(Tensor inputA, Tensor output, final int tileSize) {
        final var pid = BIDX();
        var tileA = load(inputA, pid, tileSize);
        var result = log(tileA);
        store(output, pid, result);
    }

    @Reflect
    public static void vectorLog(ComputeContext computeContext, TensorF16 inputA, TensorF16 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(inputA.m(), tileSize), () -> vectorLog(inputA, output, tileSize));
    }

    @HatTest
    public void testTile24() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = Math.powExact(2, 10);
        final int tileSize = 128;
        TensorF16 inputA = TensorF16.create(accelerator, size);
        TensorF16 result = TensorF16.create(accelerator, size);

        // Fill data
        Random r = new Random(71);
        for (int i = 0; i < size; i++) {
            inputA.array(i, F16.floatToF16(r.nextFloat()).value());
        }

        accelerator.compute((@Reflect Compute) computeContext -> vectorLog(computeContext, inputA, result, tileSize));

        IntStream.range(0, size).forEach(i -> {
            var a = Float.float16ToFloat(inputA.array(i));
            HATAsserts.assertEquals(Math.log(a), Float.float16ToFloat(result.array(i)), 0.01f);
        });
    }


    @Reflect
    public static void vectorLog2(Tensor inputA, Tensor output, final int tileSize) {
        final var pid = BIDX();
        var tileA = load(inputA, pid, tileSize);
        var result = log2(tileA);
        store(output, pid, result);
    }

    @Reflect
    public static void vectorLog2(ComputeContext computeContext, TensorF16 inputA, TensorF16 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(inputA.m(), tileSize), () -> vectorLog2(inputA, output, tileSize));
    }

    @HatTest
    public void testTile25() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = Math.powExact(2, 10);
        final int tileSize = 128;
        TensorF16 inputA = TensorF16.create(accelerator, size);
        TensorF16 result = TensorF16.create(accelerator, size);

        // Fill data
        Random r = new Random(71);
        for (int i = 0; i < size; i++) {
            inputA.array(i, F16.floatToF16(r.nextFloat()).value());
        }

        accelerator.compute((@Reflect Compute) computeContext -> vectorLog2(computeContext, inputA, result, tileSize));

        IntStream.range(0, size).forEach(i -> {
            var a = Float.float16ToFloat(inputA.array(i));
            HATAsserts.assertEquals((Math.log(a) / Math.log(2.0)), Float.float16ToFloat(result.array(i)), 0.01f);
        });
    }

    @Reflect
    public static void tilePrecedence(Tensor inputA, Tensor inputB, Tensor output, final int tileSize) {
        final var pid = BIDX();
        var tileA = load(inputA, pid, tileSize);
        var tileB = load(inputB, pid, tileSize);
        var result = mul(add(tileA, tileB), sub(tileB, tileA));
        store(output, pid, result);
    }

    @Reflect
    public static void tilePrecedence(ComputeContext computeContext, TensorF16 inputA, TensorF16 inputB, TensorF16 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(inputA.m(), tileSize), () -> tilePrecedence(inputA, inputB, output, tileSize));
    }

    @HatTest
    public void testTile26() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = Math.powExact(2, 10);
        final int tileSize = 128;
        TensorF16 inputA = TensorF16.create(accelerator, size);
        TensorF16 inputB = TensorF16.create(accelerator, size);
        TensorF16 result = TensorF16.create(accelerator, size);

        // Fill data
        Random r = new Random(71);
        for (int i = 0; i < size; i++) {
            inputA.array(i, F16.floatToF16(r.nextFloat()).value());
            inputB.array(i, F16.floatToF16(r.nextFloat()).value());
        }

        accelerator.compute((@Reflect Compute) computeContext -> tilePrecedence(computeContext, inputA, inputB, result, tileSize));

        IntStream.range(0, size).forEach(i -> {
            var a = Float.float16ToFloat(inputA.array(i));
            var b = Float.float16ToFloat(inputB.array(i));
            var o = (a + b) * (b - a);
            HATAsserts.assertEquals(o, Float.float16ToFloat(result.array(i)), 0.001f);
        });
    }

    @Reflect
    public static void trueDivRounding(Tensor result, final int tileSize) {
        final int bidx = BIDX();
        var tx = Tile.add(bidx * tileSize, arange(tileSize));
        var x = tx.asType(DType.FLOAT);
        var ty = full(shape(tileSize), 2);
        var div = truediv(x, ty, RoundingMode.APPROX);
        store(result, BIDX(), div);
    }

    @Reflect
    public static void trueDivRounding(ComputeContext computeContext, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(output.m(), tileSize), () -> trueDivRounding(output, tileSize));
    }

    @HatTest
    public void testTile27() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 512;
        final int tileSize = 16;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> trueDivRounding(computeContext, output, tileSize));
        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals((i / 2.0f), output.array(i), 0.001f);
        }
    }

    @Reflect
    public static void rounding2(Tensor result, final int tileSize) {
        final int bidx = BIDX();
        var tx = Tile.add(bidx * tileSize, arange(tileSize));
        var x = tx.asType(DType.FLOAT);
        var ty = full(shape(tileSize), 2);
        final RoundingMode roundingMode = RoundingMode.RZ;
        final RoundingMode roundingMode2 = roundingMode;  // Keep this for testing
        var addition = mul(x, ty, roundingMode2);
        store(result, BIDX(), addition);
    }

    @Reflect
    public static void rounding2(ComputeContext computeContext, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(output.m(), tileSize), () -> rounding2(output, tileSize));
    }

    @HatTest
    public void testTile28() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        final int size = 512;
        final int tileSize = 16;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> rounding2(computeContext, output, tileSize));
        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals((i * 2.0f), output.array(i), 0.001f);
        }
    }
}

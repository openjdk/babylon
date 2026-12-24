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

import hat.ComputeContext;
import hat.DType;
import hat.NDRange;
import hat.RoundingMode;
import hat.buffer.Tensor;
import hat.buffer.Tensor2DF16;
import hat.buffer.Tensor2DF32;
import hat.buffer.TensorF16;
import hat.buffer.TensorF32;
import hat.types.Tile;
import jdk.incubator.code.Reflect;

import static hat.TileContext.BIDX;
import static hat.TileContext.BIDY;
import static hat.TileContext.BLOCKSX;
import static hat.TileContext.BLOCKSY;
import static hat.TileContext.BLOCKSZ;
import static hat.TileContext.axes;
import static hat.TileContext.dimMap;
import static hat.TileContext.gather;
import static hat.TileContext.index;
import static hat.TileContext.indices;
import static hat.TileContext.load;
import static hat.TileContext.scatter;
import static hat.TileContext.shape;
import static hat.TileContext.store;
import static hat.TileContext.where;
import static hat.types.Tile.add;
import static hat.types.Tile.and;
import static hat.types.Tile.arange;
import static hat.types.Tile.cdiv;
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
import static hat.types.Tile.mma;
import static hat.types.Tile.mul;
import static hat.types.Tile.numTiles;
import static hat.types.Tile.ones;
import static hat.types.Tile.permute;
import static hat.types.Tile.reshape;
import static hat.types.Tile.rsqrt;
import static hat.types.Tile.sqrt;
import static hat.types.Tile.sub;
import static hat.types.Tile.sum;
import static hat.types.Tile.transpose;
import static hat.types.Tile.truediv;
import static hat.types.Tile.zeros;

public class HATTileKernels {

    @Reflect
    public static void vectorAddTile(TensorF32 inputA, TensorF32 inputB, TensorF32 output, final int tileSize) {
        final var pid = BIDX();
        var tileA = load(inputA, pid, tileSize);
        var tileB = load(inputB, pid, tileSize);
        var result = add(tileA, tileB);
        store(output, pid, result);
    }

    @Reflect
    public static void vectorAddTile(ComputeContext computeContext, TensorF32 inputA, TensorF32 inputB, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(inputA.m(), tileSize), () -> vectorAddTile(inputA, inputB, output, tileSize));
    }

    public static final int GROUP_SIZE_M = 8;

    // This example launches one grid (1, 1, 1).
    @Reflect
    public static void tileReduction(TensorF32 input, TensorF32 output, final int tileSize) {

        // Obtain the number of tiles
        final int numTiles = numTiles(input, 0, tileSize);

        // Initialize a tile
        var acc = full(shape(1), 0.0f);

        // Perform the sum for all blocks of tiles
        for (int i = 0; i < numTiles; i++) {
            // load tile
            var tileA = load(input, i, tileSize);
            // Perform a sum over the tile
            var res = sum(tileA, 0);
            // Store the result into the accumulator
            acc = add(acc, res);
        }

        // Store the final accumulator into global memory
        store(output, 0, acc);
    }

    @Reflect
    public static void tileReduction(ComputeContext computeContext, TensorF32 input, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(1, tileSize), () -> tileReduction(input, output, tileSize));
    }

    // Matrix transpose example
    @Reflect
    public static void transposeKernel(Tensor2DF32 inputMatrix, Tensor2DF32 transposedMatrix, final int tm, final int tn) {
        // In this example we get a 2D block.
        // The block id 0 maps to a row from the input matrix.
        // the block id 1 maps to a column from the input matrix.
        final int bidx = BIDX();
        final int bidy = BIDY();

        // Load the tile with shape tm x tn into memory
        var inputTile = load(inputMatrix, index(bidx, bidy), shape(tm, tn));

        // compute the transpose function.
        var transposedTile = transpose(inputTile);

        // store the resulting transposedTile into global memory.
        // Note that the index used are swapped.
        store(transposedMatrix, index(bidy, bidx), transposedTile);
    }

    @Reflect
    public static void computeTransposeKernel(ComputeContext computeContext, Tensor2DF32 input, Tensor2DF32 output, final int M, final int N, final int tm, final int tn) {
        computeContext.dispatchTile(NDRange.of2D(M, N, tm, tn), () -> transposeKernel(input, output, tm, tn));
    }

    @Reflect
    public static void matmulWithSwizzling(Tensor inputA, Tensor inputB, Tensor output, final int tm, final int tn, final int tk, final int M, final int N) {
        // Calculate bidx and bidy using swizzling
        final int bid = BIDX();
        final int num_bid_m = cdiv(M, tm);
        final int num_bid_n = cdiv(N, tn);
        final int num_bid_in_group = GROUP_SIZE_M * num_bid_n;

        final int group_id = bid / num_bid_in_group;
        final int first_bid_m = group_id * GROUP_SIZE_M;
        final int group_size_m = minimum(num_bid_m - first_bid_m, GROUP_SIZE_M);
        final int bidx = first_bid_m + (bid % group_size_m);
        final int bidy = (bid % num_bid_in_group) / group_size_m;

        // Calculate the total number of tiles
        final int numberOfTiles = numTiles(inputA, 1, shape(tm, tk));

        // declare the accumulator using the shapes describes as arguments
        var accumulator = zeros(shape(tm, tn));
        for (int k = 0; k < numberOfTiles; k++) {
            var tileA = load(inputA, index(bidx, k), shape(tm, tk));
            var tileB = load(inputB, index(k, bidy), shape(tk, tn));
            accumulator = mma(tileA, tileB, accumulator);
        }

        store(output, index(bidx, bidy), accumulator);
    }

    @Reflect
    public static void matmulWithSwizzling(ComputeContext computeContext, Tensor inputA, Tensor inputB, Tensor output, final int tm, final int tn, final int tk, final int M, final int N) {
        var range = NDRange.NDRange2D.of(NDRange.Global2D.of(M, N), NDRange.Local2D.of(tm, tn), NDRange.Tile2D.of(tm, tn), NDRange.Warp2D.of(true, false));
        computeContext.dispatchTile(range, () -> matmulWithSwizzling(inputA, inputB, output, tm, tn, tk, M, N));
    }

    @Reflect
    public static void matmulSimple(Tensor inputA, Tensor inputB, Tensor output, final int tm, final int tn, final int tk) {
        final int bidx = BIDX();
        final int bidy = BIDY();
        var accumulator = zeros(shape(tm, tn));
        final int numberOfTiles = numTiles(inputA, 1, shape(tm, tk));
        for (int k = 0; k < numberOfTiles; k++) {
            var tileA = load(inputA, index(bidx, k), shape(tm, tk));
            var tileB = load(inputB, index(k, bidy), shape(tk, tn));
            accumulator = mma(tileA, tileB, accumulator);
        }
        store(output, index(bidx, bidy), accumulator);
    }

    @Reflect
    public static void matmulSimple(ComputeContext computeContext, Tensor inputA, Tensor inputB, Tensor output, final int tm, final int tn, final int tk, final int M, final int N) {
        computeContext.dispatchTile(NDRange.of2D(M, N, tm, tn), () -> matmulSimple(inputA, inputB, output, tm, tn, tk));
    }

    @Reflect
    public static void partialReduction(TensorF32 input, TensorF32 output, final int tileSize) {

        // Obtain the block-thread ID
        final int pid = BIDX();

        // Perform the sum for all blocks of tiles
        var tileA = load(input, pid, tileSize);

        // Perform a sum over the tile
        var partial = sum(tileA, 0);

        // Store the partial result into global memory
        store(output, pid, partial);
    }

    @Reflect
    public static void partialReduction(ComputeContext computeContext, TensorF32 input, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(input.m(), tileSize), () -> partialReduction(input, output, tileSize));
    }

    @Reflect
    public static void vectorAddTileWithConstant(TensorF32 inputA, TensorF32 inputB, TensorF32 output, final int tileSize) {
        final var pid = BIDX();
        var tileA = load(inputA, pid, tileSize * 4);
        var tileB = load(inputB, pid, tileSize * 4);
        var result = add(tileA, tileB);
        store(output, pid, result);
    }

    @Reflect
    public static void vectorAddTileWithConstant(ComputeContext computeContext, TensorF32 inputA, TensorF32 inputB, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(inputA.m(), tileSize), () -> vectorAddTileWithConstant(inputA, inputB, output, tileSize));
    }

    @Reflect
    public static void reshapeAndPermute01(TensorF32 inputMatrix, TensorF32 output, final int tileSize) {
        final int pid = BIDX();

        // 1D shape if size: tileSize
        var tile = load(inputMatrix, pid, tileSize);

        // Reshape a 1D tile to a 2D tile with shape 2x4
        Tile reshape = reshape(tile, shape(4, 2));
        // To follow this example, let's consider the following input tile:
        // tile = [0, 1, 2, 3, 4, 5, 6, 7]
        // Then, after reshape with shape: [2, 4], we obtain the following tile:
        // 0, 1,
        // 2, 3,
        // 4, 5,
        // 6, 7,

        // Permute rows <-> columns
        Tile permute = permute(reshape, dimMap(1, 0));
        // In this case, the tile with shape [4, 2] is permuted to [1, 0]
        // After permute with 1, 0
        // 0, 2, 4, 6,
        // 1, 3, 5, 7

        // Flatten again to pass the result to a 1D Tensor
        Tile flattened = reshape(permute, shape(8));
        // from tile[1, 0 ] => tile[8]
        // After it gets flatten
        // [ 0, 2, 4, 6, 1, 3, 5, 7 ]

        // Store the final flattened tile into the output tensor buffer
        store(output, pid, flattened);
    }

    @Reflect
    public static void reshapeAndPermute01(ComputeContext computeContext, TensorF32 inputMatrix, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(inputMatrix.m(), tileSize), () -> reshapeAndPermute01(inputMatrix, output, tileSize));
    }

    @Reflect
    public static void reshapeAndPermute02(TensorF32 inputMatrix, TensorF32 output, final int tileSize) {
        final int pid = BIDX();

        // 1D shape if size: tileSize
        var tile = load(inputMatrix, pid, tileSize);

        Tile reshape = reshape(tile, shape(1, 2, 4));
        // tensor reshapes from tile[tileSize] -> tile[1, 2, 4]
        // The HAT runtime checks for compatibility of the new shape.

        // To follow this example, let's consider the following input tile:
        // tile = [0, 1, 2, 3, 4, 5, 6, 7]
        // Then, after reshape with shape: [1, 2, 4], we obtain the following tile:
        // 0, 1, 2, 3,
        // 4, 5, 6, 7,

        Tile permute = permute(reshape, dimMap(2, 0, 1));
        // The permute operation permutes the axes of the input tile.
        // In this case, the tile with shape [1, 2, 4] is permuted to [4, 1, 2]
        // After permute with 4, 1, 2
        // 0, 4,
        // 1, 5,
        // 2, 6,
        // 3, 7

        Tile flattened = reshape(permute, shape(tileSize));
        // Reshape again to flat the tile from 3D to 1D
        // from tile[4, 1, 2] => tile[8]
        // After it gets flatten
        // [ 0, 4, 1, 5, 2, 6, 3, 7 ]
        // Thus, these are the axes to check for the output

        // Store the final flattened tile into the output tensor buffer
        store(output, pid, flattened);
    }

    @Reflect
    public static void reshapeAndPermute02(ComputeContext computeContext, TensorF32 inputMatrix, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(inputMatrix.m(), tileSize), () -> reshapeAndPermute02(inputMatrix, output, tileSize));
    }

    @Reflect
    public static void arangeTile(TensorF32 output, final int tileSize) {
        // arange returns a tile [0, 1, 2, ..., (tileSize - 1) ]
        var result = arange(tileSize);
        store(output, BIDX(), result);
    }

    @Reflect
    public static void arangeTile(ComputeContext computeContext, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(output.m(), tileSize), () -> arangeTile(output, tileSize));
    }

    @Reflect
    public static void arangeTile02(TensorF32 output, final int tileSize) {
        // arange returns a tile [0, 1, 2, ..., (tileSize - 1) ]
        var result = arange(tileSize, DType.FLOAT);
        store(output, BIDX(), result);
    }

    @Reflect
    public static void arangeTile02(ComputeContext computeContext, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(output.m(), tileSize), () -> arangeTile02(output, tileSize));
    }

    @Reflect
    public static void arangeTile03(TensorF32 output, final int tileSize) {
        // arange returns a tile [2, 3, 4, ..., ((2 + 1 * (tileSize - 1))) ]
        var result = arange(tileSize, DType.FLOAT, 2);
        store(output, BIDX(), result);
    }

    @Reflect
    public static void arangeTile03(ComputeContext computeContext, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(output.m(), tileSize), () -> arangeTile03(output, tileSize));
    }

    @Reflect
    public static void arangeTile04(TensorF32 output, final int tileSize) {
        // arange returns a tile [2, 4, 6, 8, ..., (2 + 2 * (tileSize - 1)) ]
        var result = arange(tileSize, DType.FLOAT, 2, 2);
        store(output, BIDX(), result);
    }

    @Reflect
    public static void arangeTile04(ComputeContext computeContext, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(output.m(), tileSize), () -> arangeTile04(output, tileSize));
    }

    @Reflect
    public static void arangeTile05(TensorF32 output, final int tileSize) {
        // arange returns a tile [2, 4, 6, 8, ..., (2 + 2 * (tileSize - 1)) ]
        var result = arange(tileSize, DType.FLOAT, 7, -1);
        store(output, BIDX(), result);
    }

    @Reflect
    public static void arangeTile05(ComputeContext computeContext, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(output.m(), tileSize), () -> arangeTile05(output, tileSize));
    }

    @Reflect
    public static void initTileOne(TensorF32 output, final int tileSize) {
        var result = ones(shape(tileSize));
        store(output, BIDX(), result);
    }

    @Reflect
    public static void initTileOne(ComputeContext computeContext, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(output.m(), tileSize), () -> initTileOne(output, tileSize));
    }

    @Reflect
    public static void initTileOne2D(Tensor output, final int tileSize) {
        var result = ones(shape(tileSize, tileSize));
        store(output, index(BIDX(), BIDY()), result);
    }

    @Reflect
    public static void initTileOne2D(ComputeContext computeContext, Tensor2DF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of2D(output.m(), output.n(), tileSize, tileSize), () -> initTileOne2D(output, tileSize));
    }

    @Reflect
    public static void initTileOneF16(Tensor output, final int tileSize) {
        var result = ones(shape(tileSize), DType.FLOAT16);
        store(output, BIDX(), result);
    }

    @Reflect
    public static void initTileOneF16(ComputeContext computeContext, TensorF16 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(output.m(), tileSize), () -> initTileOneF16(output, tileSize));
    }

    @Reflect
    public static void initTileOne2DF16(Tensor output, final int tileSize) {
        var result = ones(shape(tileSize, tileSize), DType.FLOAT16);
        store(output, index(BIDX(), BIDY()), result);
    }

    @Reflect
    public static void initTileOne2DF16(ComputeContext computeContext, Tensor2DF16 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of2D(output.m(), output.n(), tileSize, tileSize), () -> initTileOne2DF16(output, tileSize));
    }

    @Reflect
    public static void scalarSamples(Tensor a, final int tileSize) {
        final int bidx = BIDX();
        var arange = arange(tileSize);
        var indices = add((bidx * tileSize), arange);
        store(a, BIDX(), indices);
    }

    @Reflect
    public static void scalarSample(ComputeContext computeContext, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(output.m(), tileSize), () -> scalarSamples(output, tileSize));
    }

    @Reflect
    public static void scalarSamples02(Tensor a, final int tileSize) {
        final int bidx = BIDX();
        var arange = arange(tileSize);
        var indices = add(arange, bidx * tileSize);
        store(a, BIDX(), indices);
    }

    @Reflect
    public static void scalarSamples02(ComputeContext computeContext, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(output.m(), tileSize), () -> scalarSamples02(output, tileSize));
    }

    @Reflect
    public static void sampleGatherScatter(Tensor a, Tensor b, Tensor c, final int tileSize) {
        final int bidx = BIDX();

        // Compute the indices to load/store in the gather/scatter operations
        final var arange = arange(tileSize);
        final var indices = add(arange, bidx * tileSize);

        // Load a tile using a gather operation
        // It loads the data using the indices represented by
        // the tile `indices`.
        final var aTile = gather(a, indices);
        final var bTile = gather(b, indices);

        // Store the tile using a scatter operation.
        // The tile will be store in the indices specified
        // in the tile 'indices`
        scatter(c, indices, add(aTile, bTile));
    }

    @Reflect
    public static void sampleGatherScatter(ComputeContext computeContext, TensorF32 a, TensorF32 b, TensorF32 c, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(a.m(), tileSize), () -> sampleGatherScatter(a, b, c, tileSize));
    }

    @Reflect
    public static void gatherScatter2D(Tensor a, Tensor b, final int tileM, final int tileN) {
        // Example using gathers and scatters to transpose an input matrix
        // Obtain the block thread indices
        final int bidx = BIDX();
        final int bidy = BIDY();

        // Compute the indices to load/store in the gather/scatter operations
        Tile arangeM = arange(tileM);  // [ 0, 1, ..., tileM ]
        Tile arangeN = arange(tileN);  // [ 0, 1, ..., tileN ]
        Tile indM = add(arangeM, bidx * tileM);
        Tile indN = add(arangeN, bidy * tileN);

        // Reshape to convert 1D tiles into 2D tiles
        Tile rows = reshape(indM, shape(tileM, 1));  // [ tileM x 1 ]
        Tile cols = reshape(indN, shape(1, tileN));  // [ 1 x tileN]

        // Gather X,Y tile in order
        // result tile [ tileM x tileN ]
        Tile result = gather(a, indices(rows, cols));

        // Store the result
        // Store Y,X (transpose) using the scatter operation
        scatter(b, indices(cols, rows), result);
    }

    @Reflect
    public static void gatherScatter2D(ComputeContext computeContext, Tensor2DF32 a, Tensor2DF32 b, final int tileM, final int tileN) {
        computeContext.dispatchTile(NDRange.of2D(a.m(), a.n(), tileM, tileN), () -> gatherScatter2D(a, b, tileM, tileN));
    }

    @Reflect
    public static void gatherScatter2DScalar(Tensor a, Tensor b, final int rowValue) {
        // Tensor 2D to 1D tensor
        // I accessed a specific row (rowValue) and stores the results into 1D tensor.

        // Create a tile index using [0, 1, ...]
        final int bidx = BIDX();
        Tile tileIndex = arange(rowValue);
        Tile cols = add(tileIndex, bidx * rowValue);

        // Gather a specific row from the input (a[rowValue][cols])
        Tile result = gather(a, indices(rowValue, cols));

        // Store the resulting tile into b[cols]
        scatter(b, indices(cols), result);
    }

    @Reflect
    public static void gatherScatter2DScalar(ComputeContext computeContext, Tensor2DF32 a, TensorF32 b, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(a.n(), tileSize), () -> gatherScatter2DScalar(a, b, tileSize));
    }

    /**
     * Parallel kernel using the Tile API to sum two rows from two tensors using tiles.
     * Accessing the rows and columns using gather/scatter operations. The input is 2D,
     * the output is 1D. The number of thread to run corresponds to the size of the
     * output tensor.
     *
     */
    @Reflect
    public static void twoGathers(Tensor a, Tensor b, Tensor c, int tileSize, final int row) {
        final int bix = BIDX();
        Tile tileIndex = arange(tileSize);               // [ 0 ...., 7]  (assuming a tileSize of 8)
        Tile cols = add(tileIndex, bix * tileSize); // [ 0 ...., (a.m() - 1) ]
        Tile x = gather(a, indices(row, cols));          // [ row, [0...7]]  -> Shape: [8]
        Tile y = gather(b, indices(row, cols));          // [ row, [0...7]]  -> Shape: [8]
        Tile result = add(x, y);                         // Shape [8]

        // c[i] = a[row, i] + b[row, i]
        scatter(c, indices(cols), result);               // Store shape: 8
    }

    @Reflect
    public static void twoGathers(ComputeContext computeContext, Tensor2DF32 a, Tensor2DF32 b, TensorF32 c, final int tileSize, final int row) {
        if (a.m() != b.m() && a.m() != c.m()) {
            throw new IllegalStateException("First dimension of Tensor a, b and c must match");
        }
        computeContext.dispatchTile(NDRange.of1D(c.m(), tileSize), () -> twoGathers(a, b, c, tileSize, row));
    }

    @Reflect
    public static void toTileKernel(Tensor a, Tensor b, int tileSize) {
        // F32 -> F16 transformation
        Tile result = load(a, BIDX(), tileSize).asType(DType.FLOAT16);
        store(b, BIDX(), result);
    }

    @Reflect
    public static void toTileKernel(ComputeContext computeContext, TensorF32 input, TensorF16 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(input.m(), tileSize), () -> toTileKernel(input, output, tileSize));
    }

    // F16 -> F32
    @Reflect
    public static void toTileKernel2(Tensor a, Tensor b, int tileSize) {
        final int bix = BIDX();
        Tile tileA = load(a, bix, tileSize);
        Tile result = tileA.asType(DType.FLOAT);
        store(b, bix, result);
    }

    @Reflect
    public static void toTileKernel2(ComputeContext computeContext, TensorF16 input, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(input.m(), tileSize), () -> toTileKernel2(input, output, tileSize));
    }

    @Reflect
    public static void testNumBlocks(Tensor out, final int tileSize) {
        final int x = BLOCKSX();
        final int y = BLOCKSY();
        final int z = BLOCKSZ();
        Tile result = full(shape(tileSize), x + y + z);
        store(out, BIDX(), result);
    }

    @Reflect
    public static void testNumBlocks(ComputeContext computeContext, TensorF32 output, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(output.m(), tileSize), () -> testNumBlocks(output, tileSize));
    }

    @Reflect
    public static void gatherWithMask(Tensor x, Tensor y, final int N, final int tileSize) {
        final int bidx = BIDX();
        Tile pos = Tile.add(bidx * tileSize, arange(tileSize));

        // Define a valid range: e.g., all elements rom the positions < N
        Tile validRange = lessThan(pos, N);
        // Gather all elements within the valid range, otherwise a padding value os applied.
        Tile values = gather(x, pos, validRange, 0.0f);

        // Mask: all values obtain must be positive values and within the valid range
        Tile positiveTile = greaterThan(values, 0);
        Tile positiveValuesMask = and(validRange, positiveTile);

        // set the positive values within the valid range
        scatter(y, pos, values, positiveValuesMask);
    }

    @Reflect
    public static void gatherWithMask(ComputeContext computeContext, TensorF32 x, TensorF32 y, final int N, final int tileSize) {
        computeContext.dispatchTile(NDRange.of1D(x.m(), tileSize), () -> gatherWithMask(x, y, N, tileSize));
    }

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

    @Reflect
    public static void softmax(ComputeContext computeContext, Tensor2DF32 input, Tensor2DF32 result, final int tileSize) {
        // We need to launch tileSize * input.m() threads. Each thread-block will compute a tile.
        computeContext.dispatchTile(NDRange.of1D(input.m() * tileSize, tileSize), () -> softmax(input, result, tileSize));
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
}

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
package hat.types;

import hat.DType;
import hat.DimMap;
import hat.Shape;
import hat.TileAxes;
import hat.RoundingMode;
import hat.buffer.Tensor;
import jdk.incubator.code.CodeType;
import optkl.IfaceValue;

/**
 * Data type to represent views over tensors (tiles) within the compute kernels.
 *
 * <p>Provides arithmetic, reduction, shape-transformation and construction operations
 * for the {@link Tile} Programming Model implementation.</p>
 *
 * <p>Binary operations involving two tiles are performed element-wise.
 * Operations that involve a tile and a scalar values apply the scalar
 * to every element of the tile. Compatible tile shapes may be broadcasted
 * by the compiler (or HAT Transformer).</p>
 *
 * <p>All methods in this class are compiler intrinsics. Calls made from a HAT
 * Tile kernel are replaced by the HAT Tile Transformer and lowered to the
 * backend-specific operations.</p>
 *
 * @apiNote These methods have no ordinary Java implementation and throws an
 * {@link UnsupportedOperationException} exception. Support for a Java CPU
 * execution is planned for future versions of the Tile programming model
 * implementation within HAT.
 */
public record Tile(Shape shape, DType dType) implements IfaceValue {

    /**
     * Add two tiles.
     * @param aTile tile A
     * @param bTile tile B
     *
     * @return {@link Tile}
     */
    public static Tile add(Tile aTile, Tile bTile) {
        throw new UnsupportedOperationException("Tile.add is a compiler intrinsic.");
    }

    /**
     * Add two tiles.
     * @param aTile tile A
     * @param bTile tile B
     * @param roundingMode {@link RoundingMode}
     * @return {@link Tile}
     */
    public static Tile add(Tile aTile, Tile bTile, RoundingMode roundingMode) {
        throw new UnsupportedOperationException("Tile.add is a compiler intrinsic.");
    }

    /**
     * Add a tile with a scalar value.
     *
     * @param aTile tile
     * @param val scalar value
     * @return {@link Tile}
     * @param <T extends Number>
     */
    public static <T extends Number> Tile add(Tile aTile, T val) {
        throw new UnsupportedOperationException("Tile.add is a compiler intrinsic.");
    }

    /**
     * Add a scalar value with a tile.
     *
     * @param val scalar value
     * @param tile tile
     * @return {@link Tile}
     * @param <T extends Number>
     */
    public static <T extends Number> Tile add(T val, Tile tile) {
        throw new UnsupportedOperationException("Tile.add is a compiler intrinsic.");
    }

    /**
     * Subtract two tiles
     *
     * @param aTile tile A
     * @param bTile tile B
     * @return {@link Tile}
     */
    public static Tile sub(Tile aTile, Tile bTile) {
        throw new UnsupportedOperationException("Tile.sub is a compiler intrinsic.");
    }

    /**
     * Subtract two tiles
     *
     * @param aTile tile A
     * @param bTile tile B
     * @param roundingMode {@link RoundingMode}
     * @return {@link Tile}
     */
    public static Tile sub(Tile aTile, Tile bTile, RoundingMode roundingMode) {
        throw new UnsupportedOperationException("Tile.sub is a compiler intrinsic.");
    }


    /**
     * Subtract a scalar value from a tile
     *
     * @param tile tile
     * @param val scalar value
     * @return {@link Tile}
     * @param <T extends Number>
     */
    public static <T extends Number> Tile sub(Tile tile, T val) {
        throw new UnsupportedOperationException("Tile.sub is a compiler intrinsic.");
    }

    /**
     * Subtract a tile from a scalar value. The value is broadcasted to the tile size.
     *
     * @param val value
     * @param tile tile
     * @return {@link Tile}
     * @param <T extends Number>
     */
    public static <T extends Number> Tile sub(T val, Tile tile) {
        throw new UnsupportedOperationException("Tile.sub is a compiler intrinsic.");
    }

    /**
     * Multiply two tiles
     *
     * @param aTile tile A
     * @param bTile tile B
     * @return {@link Tile}
     */
    public static Tile mul(Tile aTile, Tile bTile) {
        throw new UnsupportedOperationException("Tile.mul is a compiler intrinsic.");
    }

    /**
     * Multiply two tiles
     * @param aTile tile A
     * @param bTile tile B
     * @param roundingMode {@link RoundingMode}
     * @return {@link Tile}
     */
    public static Tile mul(Tile aTile, Tile bTile, RoundingMode roundingMode) {
        throw new UnsupportedOperationException("Tile.mul is a compiler intrinsic.");
    }

    /**
     * Multiply a tile by a scalar value
     *
     * @param tile tile
     * @param val scalar value
     * @return {@link Tile}
     * @param <T extends Number>
     */
    public static <T extends Number> Tile mul(Tile tile, T val) {
        throw new UnsupportedOperationException("Tile.mul is a compiler intrinsic.");
    }

    /**
     * Multiply a value by a tile.
     *
     * @param tile tile
     * @param val scalar value
     * @return {@link Tile}
     * @param <T extends Number>
     */
    public static <T extends Number> Tile mul(T val, Tile tile) {
        throw new UnsupportedOperationException("Tile.mul is a compiler intrinsic.");
    }

    /**
     * Perform the `exp` operation on a Tile
     * @param tile input tile
     * @return {@link Tile}
     */
    public static Tile exp(Tile tile) {
        throw new UnsupportedOperationException("Tile.exp is a compiler intrinsic.");
    }

    /**
     * Perform the `exp` operation on a Tile with a rounding mode.
     * @param tile input tile
     * @param roundingMode {@link RoundingMode}
     * @return {@link Tile}
     */
    public static Tile exp(Tile tile, RoundingMode roundingMode) {
        throw new UnsupportedOperationException("Tile.exp is a compiler intrinsic.");
    }

    /**
     * Perform the `exp2` operation on a Tile
     * @param tile input tile
     * @return {@link Tile}
     */
    public static Tile exp2(Tile tile) {
        throw new UnsupportedOperationException("Tile.exp2 is a compiler intrinsic.");
    }

    /**
     * Performs sqrt of the input tile
     * @param tile input tile
     * @return {@link Tile}
     */
    public static Tile sqrt(Tile tile) {
        throw new UnsupportedOperationException("Tile.sqrt is a compiler intrinsic.");
    }

    /**
     * Performs sqrt of the input tile with a rounding mode
     * @param tile input tile
     * @param roundingMode {@link RoundingMode}
     * @return {@link Tile}
     */
    public static Tile sqrt(Tile tile, RoundingMode roundingMode) {
        throw new UnsupportedOperationException("Tile.sqrt is a compiler intrinsic.");
    }


    /**
     * Performs rsqrt of the input tile
     * @param tile input tile
     * @return {@link Tile}
     */
    public static Tile rsqrt(Tile tile) {
        throw new UnsupportedOperationException("Tile.rsqrt is a compiler intrinsic.");
    }

    /**
     * Performs log on a tile
     * @param tile input tile
     * @return {@link Tile}
     */
    public static Tile log(Tile tile) {
        throw new UnsupportedOperationException("Tile.log is a compiler intrinsic.");
    }

    /**
     * Performs log2 on a tile
     * @param tile input tile
     * @return {@link Tile}
     */
    public static Tile log2(Tile tile) {
        throw new UnsupportedOperationException("Tile.log2 is a compiler intrinsic.");
    }

    /**
     * True division aTile / bTile
     *
     * @param aTile numerator tile
     * @param bTile denominator tile
     * @return {@link Tile}
     */
    public static Tile truediv(Tile aTile, Tile bTile) {
        throw new UnsupportedOperationException("Tile.truediv is a compiler intrinsic.");
    }

    /**
     * True division aTile / bTile with a rounding mode.
     *
     * @param aTile numerator tile
     * @param bTile denominator tile
     * @param tileRoundingMode {@link RoundingMode}
     * @return {@link Tile}
     */
    public static Tile truediv(Tile aTile, Tile bTile, RoundingMode tileRoundingMode) {
        throw new UnsupportedOperationException("Tile.truediv is a compiler intrinsic.");
    }

    /**
     * True division aTile / val
     *
     * @param tile numerator tile
     * @param val denominator
     * @return {@link Tile}
     */
    public static <T extends Number> Tile truediv(Tile tile, T val) {
        throw new UnsupportedOperationException("Tile.truediv is a compiler intrinsic.");
    }

    /**
     * True division val / tile.
     *
     * @param val numerator
     * @param tile denominator tile
     * @return {@link Tile}
     */
    public static <T extends Number> Tile truediv(T val, Tile tile) {
        throw new UnsupportedOperationException("Tile.truediv is a compiler intrinsic.");
    }

    /**
     * Ceil division (aTile / bTile).
     *
     * @param aTile numerator tile
     * @param bTile denominator tile
     * @return {@link Tile}
     */
    public static Tile cdiv(Tile aTile, Tile bTile) {
        throw new UnsupportedOperationException("Tile.cdiv is a compiler intrinsic.");
    }

    /**
     * Ceil division (tile / val),
     *
     * @param tile numerator tile
     * @param val denominator tile
     * @return {@link Tile}
     */
    public static <T extends Number> Tile cdiv(Tile tile, T val) {
        throw new UnsupportedOperationException("Tile.cdiv is a compiler intrinsic.");
    }

    /**
     * Ceil division (val / tile),
     *
     * @param val numerator tile
     * @param tile denominator tile
     * @return {@link Tile}
     */
    public static <T extends Number> Tile cdiv(T val, Tile tile) {
        throw new UnsupportedOperationException("Tile.cdiv is a compiler intrinsic.");
    }

    /**
     * Ceil division (a / b).
     *
     * @param a numerator tile
     * @param b denominator tile
     * @return int value.
     */
    public static int cdiv(int a, int b) {
        throw new UnsupportedOperationException("Tile.cdiv is a compiler intrinsic.");
    }

    /**
     * Transpose the two axes of the input tile. If the input tile is 2-dimensional,
     * then the axes are transposed. If the input tile is n-dimensional (n > 2),
     * then this operation only transposes the first two axes.
     *
     * @param tile
     * @return {@link Tile}
     */
    public static Tile transpose(Tile tile) {
        throw new UnsupportedOperationException("Tile.transpose is a compiler intrinsic.");
    }

    /**
     * Reshape an input tile with another shape.
     *
     * @param aTile
     * @param aShape
     *
     * @return {@link Tile}
     */
    public static Tile reshape(Tile aTile, Shape aShape) {
        throw new UnsupportedOperationException("Tile.reshape is a compiler intrinsic.");
    }

    /**
     * Performs a sum reduction on the tile along all axis of the input tile.
     * @param aTile input tile.
     * @return {@link Tile}
     */
    public static Tile sum(Tile aTile) {
        throw new UnsupportedOperationException("Tile.sum is a compiler intrinsic.");
    }

    /**
     * Performs a sum reduction of the input tile for the given axis. The output tile
     * does not preserve the dimensions of the input tile.
     * @param aTile input tile
     * @param axis axis for the reduction
     * @return {@link Tile}
     */
    public static Tile sum(Tile aTile, int axis) {
        throw new UnsupportedOperationException("Tile.sum is a compiler intrinsic.");
    }

    /**
     * Performs a sum reduction on the input tile along the specified axis. The output
     * dimensions will be preserved if the keepDim flag is set to true.
     *
     * @param aTile input tile
     * @param axis axis for the reduction
     * @param keepDims flag to indicate if the output tile dimensions will be preserved.
     * @return {@link Tile}
     */
    public static Tile sum(Tile aTile, int axis, boolean keepDims) {
        throw new UnsupportedOperationException("Tile.sum is a compiler intrinsic.");
    }

    /**
     * Performs a sum reduction on the input tile along with all the specified axis.
     * The output dimensions will be preserved if the keepDim flag is set to true.
     *
     * @param aTile input tile
     * @param axis list of axis to perform the sum reduction over the input tile.
     * @param keepDims flag to indicate if the output tile dimensions will be preserved.
     * @return {@link Tile}
     */
    public static Tile sum(Tile aTile, TileAxes axis, boolean keepDims) {
        throw new UnsupportedOperationException("Tile.sum is a compiler intrinsic.");
    }

    /**
     * Computes the min value of an input Tile. The output is another Tile.
     * The min reduction is applied to all elements for any given shape/rank.
     * The output tile does not preserve the input tile rank.
     * @param aTile input tile
     * @return {@link Tile}
     */
    public static Tile min(Tile aTile) {
        throw new UnsupportedOperationException("Tile.min is a compiler intrinsic.");
    }

    /**
     * Computes the min value of an input tile for a given axis. The number of dimensions
     * for the output tile is determined by the keepDims flag. If true, the returned tile
     * preserves the input dimensions.
     *
     * @param aTile input tile.
     * @param axis axis within the input tile to perform the min reduction
     * @param keepDims flag to indicate if the output tile preserves the input dimensions.
     * @return {@link Tile}
     */
    public static Tile min(Tile aTile, int axis, boolean keepDims) {
        throw new UnsupportedOperationException("Tile.min is a compiler intrinsic.");
    }

    /**
     * Computes the min value of an input tile for a given set of axes. The number of dimensions
     * for the output tile is determined by the keepDims flag. If true, the returned tile
     * preserves the input dimensions.
     *
     * @param aTile input tile.
     * @param axis list of axes within the input tile to perform the min reduction.
     * @param keepDims flag to indicate if the output tile preserves the input dimensions.
     * @return {@link Tile}
     */
    public static Tile min(Tile aTile, TileAxes axis, boolean keepDims) {
        throw new UnsupportedOperationException("Tile.min is a compiler intrinsic.");
    }

    /**
     * Selects the min value between two scalars
     * @param a
     * @param b
     * @return int
     */
    public static int minimum(final int a, final int b) {
        throw new UnsupportedOperationException("Tile.min is a compiler intrinsic.");
    }

    /**
     * Elememtwise minimum operation between two tiles
     * @param aTile LHS tile
     * @param bTile RHS tile
     * @return {@link Tile}
     */
    public static Tile minimum(Tile aTile, Tile bTile) {
        throw new UnsupportedOperationException("Tile.min is a compiler intrinsic.");
    }

    /**
     * Performs a max reduction on the input tile for all axes of the tile.
     * @param tile input tile
     * @return {@link Tile}
     */
    public static Tile max(Tile tile) {
        throw new UnsupportedOperationException("Tile.max is a compiler intrinsic.");
    }

    /**
     * Performs a max reduction on the input tile for the specified axis. The output
     * dimensions depends on the {@code keepsDim} flag. If true, it preserves
     * the number of dimensions from the input tile.

     * @param tile input tile
     * @param axis axis. Must be within the rank of the input tile.
     * @param keepDims flag to preserve the dimensions from the input tile.
     * @return {@link Tile}
     */
    public static Tile max(Tile tile, int axis, boolean keepDims) {
        throw new UnsupportedOperationException("Tile.max is a compiler intrinsic.");
    }

    /**
     * Perform a max reduction on the input tile for the specified list of axes.
     * The output dimensions depends on the {@code keepsDim} flag. If true, it preserves
     * the number of dimensions from the input tile.
     *
     * @param tile input tile
     * @param axes list of axes
     * @param keepDims flag to preserve dimensions from the input tile
     * @return {@link Tile}
     */
    public static Tile max(Tile tile, TileAxes axes, boolean keepDims) {
        throw new UnsupportedOperationException("Tile.max is a compiler intrinsic.");
    }

    /**
     * Element-wise maximum on two tiles.
     * @param tileA LHS tile
     * @param tileB RHS tile
     * @return {@link Tile}
     */
    public static Tile maximum(Tile tileA, Tile tileB) {
        throw new UnsupportedOperationException("Tile.maximum is a compiler intrinsic.");
    }

    /**
     * Computes the number of tiles for an input tensor using the axis (second parameter)
     * with the tile size.
     * @param input Inpute tensor from global memory.
     * @param axis dimension to compute
     * @param tileSize input tile size. This is equivalent to shape(value).
     * @return {@link Tile}
     */
    public static int numTiles(Tensor input, int axis, int tileSize) {
        throw new UnsupportedOperationException("Tile.numTiles is a compiler intrinsic.");
    }

    /**
     * Computes the number of tiles for an input tensor using the axis (second parameter)
     * with the specified shape.
     * @param input Inpute tensor from global memory.
     * @param axis dimension to compute
     * @param shape a sequence of int values to specify the shape of the tile
     * @return {@link Tile}
     */
    public static int numTiles(Tensor input, int axis, Shape shape) {
        throw new UnsupportedOperationException("Tile.numTiles is a compiler intrinsic.");
    }

    /**
     * Creates and initializes a tile with a specific shape to a given float (F32) value.
     * @param shape input shape
     * @param value init value
     * @return {@link Tile}
     */
    public static Tile full(Shape shape, float value) {
        throw new UnsupportedOperationException("Tile.full is a compiler intrinsic.");
    }

    /**
     * Perform a Matrix-Multiple-Accumulate operation (a * b + c)
     * @param tileA tile A
     * @param tileB tile B
     * @param accumulator accumulator
     * @return {@link Tile}
     */
    public static Tile mma(Tile tileA, Tile tileB, Tile accumulator) {
        throw new UnsupportedOperationException("Tile.mma is a compiler intrinsic.");
    }

    /**
     * It creates a new tile and set the initial value to zeros.
     * By default, the tensor type is {@link hat.DType#FLOAT}.
     * @param shape
     * @return {@link Tile}
     */
    public static Tile zeros(Shape shape) {
        throw new UnsupportedOperationException("Tile.zeros is a compiler intrinsic.");
    }

    /**
     * It creates a new tile and set the initial value to ones.
     * By default, the tensor type is {@link hat.DType#FLOAT}.
     * @param shape
     * @return {@link Tile}
     */
    public static Tile ones(Shape shape) {
        throw new UnsupportedOperationException("Tile.ones is a compiler intrinsic.");
    }

    /**
     * It creates a new tile and set the initial value to ones.
     *
     * @param shape
     * @param codeType
     *
     * @return {@link Tile}
     */
    public static Tile ones(Shape shape, CodeType codeType) {
        throw new UnsupportedOperationException("Tile.ones is a compiler intrinsic.");
    }


    /**
     * Creates a 1D-tile with sequence elements starting with zero.
     * <p>
     * <code>
     * var tile = Tile.arange(4); // [0, 1, 2, 3]
     * </code>
     * </p>
     * <p>
     * DType for this expression is Integer (JavaType.INT)
     *
     * @param size
     * @return {@link Tile}
     */
    public static Tile arange(final int size) {
        throw new UnsupportedOperationException("Tile.arange is a compiler intrinsic.");
    }

    /**
     * Creates a 1D-tile with sequence elements starting with zero with a specific dType.
     * <p>
     * <code>
     * var tile = Tile.arange(4, DType.FLOAT); // [0.0f, 1.0f, 2.0f, 3.0f]
     * </code>
     * </p>
     * <p>
     *
     * @param size Tile size
     * @param dType dType
     * @return {@link Tile}
     */
    public static Tile arange(final int size, CodeType dType) {
        throw new UnsupportedOperationException("Tile.arange is a compiler intrinsic.");
    }

    /**
     * Creates a 1D-tile with sequence of elements starting with "start",
     * in increments of 1 (step set to one).
     * <p>
     * <code>
     * var tile = Tile.arange(4, DType.INT, 2); // [2, 3, 4, 5]
     * </code>
     * </p>
     *
     * @param size tile size
     * @param dType Type of the Tensor. Use the class {@link hat.DType} to obtain the type
     * @param start start value
     * @return {@link Tile}
     */
    public static Tile arange(final int size, CodeType dType, final int start) {
        throw new UnsupportedOperationException("Tile.arange is a compiler intrinsic.");
    }


    /**
     * Creates a 1D-tile with sequence of elements starting with "start",
     * in increments of "step".
     * <p>
     * <code>
     * var tile = Tile.arange(4, DType.INT, 2, 2); // [2, 4, 6, 8]
     * </code>
     * </p>
     *
     * @param size tile size
     * @param dType Type of the Tensor. Use the class {@link hat.DType} to obtain the type
     * @param start start value
     * @param step step value
     * @return {@link Tile}
     */
    public static Tile arange(final int size, CodeType dType, final int start, final int step) {
        throw new UnsupportedOperationException("Tile.arange is a compiler intrinsic.");
    }

    /**
     * Arbitrary reordering of the axis of the input tensor according to the {@link DimMap} object.
     *
     * @param tile
     * @param dimMap
     *
     * {@snippet :
     *  // if inputTile is of shape:
     *  // [0, 1, 2, 3,
     *  // 4, 5, 6, 7]
     *  // Then, after the following permute:
     *  // 0, 4,
     *  // 1, 5,
     *  // 2, 6,
     *  // 3, 7
     *  var tile = Tile.permute(inputTile, TileContext.dimension(2, 0, 1));
     * }
     *
     * @return {@link Tile}
     */
    public static Tile permute(Tile tile, DimMap dimMap) {
        throw new UnsupportedOperationException("Tile.permute is a compiler intrinsic.");
    }

    /**
     * Computes tile < n
     * @param tileA : tile
     * @param n : scalar value
     * @return {@link Tile}
     */
    public static Tile lessThan(Tile tileA, Number n) {
        throw new UnsupportedOperationException("Tile#lessThan is a compiler intrinsic.");
    }

    /**
     * Computes tileA < tileB
     * @param tileA
     * @param tileB
     * @return {@link Tile}
     */
    public static Tile lessThan(Tile tileA, Tile tileB) {
        throw new UnsupportedOperationException("Tile#lessThan is a compiler intrinsic.");
    }

    /**
     * Computes tile > n
     * @param tile
     * @param n : scalar value
     * @return {@link Tile}
     */
    public static Tile greaterThan(Tile tile, Number n) {
        throw new UnsupportedOperationException("Tile#greaterThan is a compiler intrinsic.");
    }

    /**
     * Computes tileA > tileB
     * @param tileA: tile
     * @param tileA: tile
     * @return {@link Tile}
     */
    public static Tile greaterThan(Tile tileA, Tile tileB) {
        throw new UnsupportedOperationException("Tile#greaterThan is a compiler intrinsic.");
    }

    /**
     * Computes tile & tileB
     * @param tileA
     * @param tileB
     * @return {@link Tile}
     */
    public static Tile and(Tile tileA, Tile tileB) {
        throw new UnsupportedOperationException("Tile#and is a compiler intrinsic.");
    }

    /**
     * Computes tile | tileB
     * @param tileA
     * @param tileB
     * @return {@link Tile}
     */
    public static Tile or(Tile tileA, Tile tileB) {
        throw new UnsupportedOperationException("Tile#or is a compiler intrinsic.");
    }

    /**
     * Convert input a tile type into another type using the class {@link DType}.
     * This applies a default rounding mode which is round to nearest with ties to even.
     *
     * @param dType dType
     * @return {@link Tile}
     */
    public Tile asType(CodeType dType) {
        throw new UnsupportedOperationException("Tile#toType is a compiler intrinsic.");
    }
}

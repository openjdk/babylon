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
package hat;

import hat.buffer.Tensor;
import hat.types.Tile;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Interface to provide an execution-context and memory operations for the
 * implementation of a Tile Programming Model in HAT.
 *
 * <p>A Tile programming model expresses kernels (compute methods to be offloaded
 * and accelerated on specialized hardware such as GPUs) in terms of multidimensional
 * arrays, called {@link Tile tiles}, rather than individual accelerator threads.
 * </p>
 *
 * <p>Each tile-program instance obtains its identifier in the thread-block dispatch
 * by calling the methods {@link #BIDX()}, {@link #BIDY()}, and {@link #BIDZ()}.
 * Based on these ids, developers can load tiles, operate on tiles and store
 * the resulting tiles to tensors in parallel.</p>
 *
 * <p>For example, the following code-snippet shows a tile version of a vector addition:</p>
 * <p>
 * {@snippet :
 * final int pid = TileContext.BIDX();
 * Tile a = TileContext.load(inputTensorA, pid, tileSize);
 * Tile b = TileContext.load(inputTensorB, pid, tileSize);
 * Tile result = Tile.add(a, b);
 * TileContext.store(output, pid, result);
 *}
 *
 * @apiNote The block-index, load and store operations are implemented as tile-kernel
 * intrinsics. Invocation to these methods are replaced by the HAT Transformer during
 * Just-In-Time Compilation and lowered to the corresponding low-level operations
 * during the code generation (e.g., CUDA Tile C++).
 *
 * @apiNote Currently, there is no Java implementation for the following block-index,
 * load and store operations. However, this is planned for future iterations of the
 * Tile Programming Model implementation within HAT.
 *
 */
public interface TileContext {

    /**
     * Returns the thead-block index of the current tile program along the first dimension.
     *
     * @return the block index along the first dimension.
     * @throws UnsupportedOperationException if the method is invoked as ordinary Java code
     */
    static int BIDX() {
        throw new UnsupportedOperationException("TileContext.BIDX() is a compiler intrinsic.");
    }

    /**
     * Returns the thead-block index of the current tile program along the second dimension.
     *
     * @return the block index along the second dimension.
     * @throws UnsupportedOperationException if the method is invoked as ordinary Java code
     */
    static int BIDY() {
        throw new UnsupportedOperationException("TileContext.BIDY() is a compiler intrinsic.");
    }

    /**
     * Returns the thead-block index of the current tile program along the third dimension.
     *
     * @return the block index along the third dimension.
     * @throws UnsupportedOperationException if the method is invoked as ordinary Java code
     */
    static int BIDZ() {
        throw new UnsupportedOperationException("TileContext.BIDZ() is a compiler intrinsic.");
    }

    /**
     * Returns the number of blocks for the first dimension
     *
     * @return int value
     */
    static int BLOCKSX() {
        throw new UnsupportedOperationException("TileContext.BLOCKSX() is a compiler intrinsic.");
    }

    /**
     * Returns the number of blocks for the second dimension
     * @return int value
     */
    static int BLOCKSY() {
        throw new UnsupportedOperationException("TileContext.BLOCKSY() is a compiler intrinsic.");
    }

    /**
     * Returns the number of blocks for the third dimension
     * @return int value
     */
    static int BLOCKSZ() {
        throw new UnsupportedOperationException("TileContext.BLOCKSZ() is a compiler intrinsic.");
    }

    /**
     * Loads an n-dimensional tile from an input tensor in global memory..
     *
     * @param buffer: tensor from which to load the tile from.
     * @param pid: index of the tile within the input tensor
     * @param tileSize: indicates the number of elements in the tile.
     *                For better performance, use a multiple of 16.
     * @return the loaded {@link Tile}
     * @throws UnsupportedOperationException if the method is invoked as ordinary Java code
     */
    static Tile load(Tensor buffer, int pid, int tileSize) {
        throw new UnsupportedOperationException("TileContext.load() is a compiler intrinsic.");
    }

    /**
     * Loads an n-dimensional tile from an input tensor in global memory.
     *
     * @param buffer: tensor from which to load the tile from.
     * @param tileIndex: the coordinates of the tile to load
     * @param shape: indicates the shape (size for each dimension) of the tile to load.
     *                For better performance, use a multiple of 16 for each dimension.
     * @return the loaded {@link Tile}
     * @throws UnsupportedOperationException if the method is invoked as ordinary Java code
     */
    static Tile load(Tensor buffer, TileIndex tileIndex, Shape shape) {
        throw new UnsupportedOperationException("TileContext.load() is a compiler intrinsic.");
    }

    /**
     * Stores a tile into a Tensor in global memory.
     *
     * @param buffer the destination tensor.
     * @param pid the thread-block id
     * @param result the resulting tile to store.
     * @throws UnsupportedOperationException if the method is invoked as ordinary Java code
     */
    static void store(Tensor buffer, int pid, Tile result) {
        throw new UnsupportedOperationException("TileContext.store() is a compiler intrinsic.");
    }

    /**
     * Stores a tile into a Tensor in global memory.
     *
     * @param buffer the destination tensor
     * @param tileIndex the n-dimensional thread-block index in which store the tile
     * @param result the tile to store
     * @throws UnsupportedOperationException if the method is invoked as ordinary Java code
     */
    static void store(Tensor buffer, TileIndex tileIndex, Tile result) {
        throw new UnsupportedOperationException("TileContext.store() is a compiler intrinsic.");
    }


    /**
     * Provide a list of axes to be used to load/store tiles.
     *
     * @param index list of axes
     * @return {@link TileIndex}
     */
    static TileIndex index(int...index) {
        return new TileIndex(Arrays.stream(index).boxed().toList());
    }

    static TileIndices indices(Tile...tileIndices) {
        List<List<Integer>> shapes = new ArrayList<>(tileIndices.length);
        return getTileIndices(tileIndices, shapes);
    }

    static TileIndices indices(final int index, Tile...tileIndices) {
        List<List<Integer>> shapes = new ArrayList<>(tileIndices.length);
        shapes.add(List.of());
        return getTileIndices(tileIndices, shapes);
    }

    static TileAxes axes(int...index) {
        return new TileAxes(Arrays.stream(index).boxed().toList());
    }

    /**
     * Creates a n-dimensional tile shape.
     *
     * @return {@link Shape}
     */
    static Shape shape(int ... shape) {
        return new Shape(Arrays.stream(shape).boxed().toList());
    }

    /**
     * List of indices of a tile to be used in operations such as
     * {@link Tile#permute(Tile, DimMap)}
     *
     * @param dimMap
     * @return {@link DimMap}
     */
    static DimMap dimMap(int ... dimMap) {
        return new DimMap(Arrays.stream(dimMap).boxed().toList());
    }

    /**
     * Loads a tile from an input tensor specified by the tile indices.
     * @param tensorBuffer input tensor (from global memory)
     * @param indices tile that represents the indices to load
     * @return {@link Tile}
     * @throws UnsupportedOperationException if the method is invoked as ordinary Java code
     */
    static Tile gather(Tensor tensorBuffer, Tile indices) {
        throw new UnsupportedOperationException("TileContext.gather() is a compiler intrinsic.");
    }

    static Tile gather(Tensor tensorBuffer, TileIndices indices) {
        throw new UnsupportedOperationException("TileContext.gather() is a compiler intrinsic.");
    }

    static Tile gather(Tensor tensorBuffer, Tile indices, Tile mask, float paddingValue) {
        throw new UnsupportedOperationException("TileContext.gather() is a compiler intrinsic.");
    }

    static Tile gather(Tensor tensorBuffer, TileIndices indices, Tile mask, float paddingValue) {
        throw new UnsupportedOperationException("TileContext.gather() is a compiler intrinsic.");
    }

    /**
     * Stores a tile value into a tensor (global memory) specific by a tile index.
     * @param tensorBuffer tensor in global memory
     * @param indices indices represented by a Tile
     * @param resultTile tile to store
     * @throws UnsupportedOperationException if the method is invoked as ordinary Java code
     */
    static void scatter(Tensor tensorBuffer, Tile indices, Tile resultTile) {
        throw new UnsupportedOperationException("TileContext.scatter() is a compiler intrinsic.");
    }

    static void scatter(Tensor tensorBuffer, TileIndices indices, Tile resultTile) {
        throw new UnsupportedOperationException("TileContext.scatter() is a compiler intrinsic.");
    }

    static void scatter(Tensor tensorBuffer, Tile indices, Tile resultTile, Tile mask) {
        throw new UnsupportedOperationException("TileContext.scatter() is a compiler intrinsic.");
    }

    static void scatter(Tensor tensorBuffer, TileIndices indices, Tile resultTile, Tile mask) {
        throw new UnsupportedOperationException("TileContext.scatter() is a compiler intrinsic.");
    }

    /**
     * Returns elements tiles x or y if the condition is true or false.
     * @param condition tile condition
     * @param x first tile
     * @param y second tile
     * @return {@link Tile}
     */
    static Tile where(Tile condition, Tile x, Tile y) {
        throw new UnsupportedOperationException("TileContext.scatter() is a compiler intrinsic.");
    }

    private static TileIndices getTileIndices(Tile[] tileIndices, List<List<Integer>> shapes) {
        for (Tile t : tileIndices) {
            shapes.add(t.shape().dimensions());
        }
        return new TileIndices(shapes);
    }
}

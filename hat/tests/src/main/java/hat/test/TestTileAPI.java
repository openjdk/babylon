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
import hat.backend.Backend;
import hat.buffer.Tensor2DF16;
import hat.buffer.Tensor2DF32;
import hat.buffer.TensorF16;
import hat.buffer.TensorF32;
import hat.test.annotation.HatTest;
import hat.test.engine.TestUtils;
import hat.test.exceptions.HATAsserts;
import jdk.incubator.code.Reflect;

import java.lang.invoke.MethodHandles;
import java.util.List;
import java.util.Random;

/**
 * How to run?
 *
 * <p>
 * <code>
 * java @.ffi-cuda-test hat.test.TestTileAPI
 * </code>
 * </p>
 *
 */
public class TestTileAPI {

    @HatTest
    public void testTile00() {
        var accelerator = createCUDAAccelerator();
        final int size = 1024;
        final int tileSize = 32;
        TensorF32 inputA = TensorF32.create(accelerator, size);
        TensorF32 inputB = TensorF32.create(accelerator, size);

        // Fill data
        Random r = new Random(71);
        for (int i = 0; i < size; i++) {
            inputA.array(i, r.nextFloat());
            inputB.array(i, r.nextFloat());
        }

        TensorF32 result = TensorF32.create(accelerator, size);

        // Invoking the kernel multiple times to check the code cache
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.vectorAddTile(computeContext, inputA, inputB, result, tileSize));
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.vectorAddTile(computeContext, inputA, inputB, result, tileSize));

        // change the tile size
        final int newTileSize = 16;
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.vectorAddTile(computeContext, inputA, inputB, result, newTileSize));

        // Alternate the tile size
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.vectorAddTile(computeContext, inputA, inputB, result, tileSize));
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.vectorAddTile(computeContext, inputA, inputB, result, newTileSize));

        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals((inputA.array(i) + inputB.array(i)), result.array(i), 0.01f);
        }
    }

    @HatTest
    public void testTile01() {
        var accelerator = createCUDAAccelerator();
        final int size = Math.powExact(2, 16);
        final int tileSize = 64;
        TensorF32 inputA = TensorF32.create(accelerator, size);
        TensorF32 inputB = TensorF32.create(accelerator, size);
        TensorF32 result = TensorF32.create(accelerator, size);

        // Fill data
        Random r = new Random(19);
        for (int i = 0; i < size; i++) {
            inputA.array(i, r.nextFloat());
            inputB.array(i, r.nextFloat());
        }

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.vectorAddTile(computeContext, inputA, inputB, result, tileSize));

        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals((inputA.array(i) + inputB.array(i)), result.array(i), 0.01f);
        }
    }

    @HatTest
    public void testTile02() {
        var accelerator = createCUDAAccelerator();

        final int size = Math.powExact(2, 12);
        final int tileSize = 64;

        TensorF32 input = TensorF32.create(accelerator, size);
        TensorF32 result = TensorF32.create(accelerator, 1);

        // fill input
        Random r = new Random(71);
        for (int k = 0; k < size; k++) {
            input.array(k, r.nextFloat(1));
        }

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.tileReduction(computeContext, input, result, tileSize));

        float acc = 0.0f;
        for (int k = 0; k < size; k++) {
            acc += input.array(k);
        }

        HATAsserts.assertEquals(acc, result.array(0), 0.01f);
    }

    @HatTest
    public void testTile03() {
        var accelerator = createCUDAAccelerator();

        final int M = 1024;
        final int N = 512;
        final int tileSize = 128;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, M, N);
        Tensor2DF32 result = Tensor2DF32.create(accelerator, N, M);

        Random r = new Random(19);
        for (int i = 0; i < input.m(); i++) {
            for (int j = 0; j < input.n(); j++) {
                input.array((long) i * input.n() + j, r.nextFloat());
            }
        }

        // Launch kernel
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.computeTransposeKernel(computeContext, input, result, M, N, tileSize, tileSize));

        // Check results
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                HATAsserts.assertEquals(input.array(i * N + j), result.array(j * M + i), 0.00f);
            }
        }
    }

    /**
     * Matmul with swizzling in FP32 with block 64,64,64
     *
     */
    @HatTest
    public void testTile04() {
        var accelerator = createCUDAAccelerator();
        final int size = 1024;
        Tensor2DF16 matrixA = Tensor2DF16.create(accelerator, size, size);
        Tensor2DF16 matrixB = Tensor2DF16.create(accelerator, size, size);
        Tensor2DF32 matrixC = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 matrixSeq = Tensor2DF32.create(accelerator, size, size);

        // Initialize matrices (A and B have the same size)
        Random r = new Random(19);
        for (int i = 0; i < size * size; i++) {
            matrixA.array(i, Float.floatToFloat16(r.nextFloat()));
            matrixB.array(i, Float.floatToFloat16(r.nextFloat()));
        }

        final int tm = 64;
        final int tn = 64;
        final int tk = 64;
        accelerator.compute((@Reflect Compute) computeContext -> {
            HATTileKernels.matmulWithSwizzling(computeContext, matrixA, matrixB, matrixC, tm, tn, tk, size, size);
        });

        runSequential(matrixA, matrixB, matrixSeq, size);
        checkResult(matrixSeq, matrixC);
    }

    /**
     * Matmul without swizzling in FP16 with block 64,64,64
     */
    @HatTest
    public void testTile05() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024;
        Tensor2DF32 matrixA = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 matrixB = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 matrixC = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 matrixSeq = Tensor2DF32.create(accelerator, size, size);

        // Initialize matrices (A and B have the same size)
        Random r = new Random(19);
        for (int j = 0; j < size * size; j++) {
            matrixA.array(j, r.nextFloat());
            matrixB.array(j, r.nextFloat());
        }

        final int tm = 64;
        final int tn = 64;
        final int tk = 64;
        accelerator.compute((@Reflect Compute) computeContext -> {
            HATTileKernels.matmulSimple(computeContext, matrixA, matrixB, matrixC, tm, tn, tk, size, size);
        });

        runSequential(matrixA, matrixB, matrixSeq, size);
        checkResult(matrixSeq, matrixC);
    }

    /**
     * Matmul with swizzling in FP16 with block sizes 64,64,64 (best on RTX 5060) for 1Kx1K matmul.
     */
    @HatTest
    public void testTile06() {
        var accelerator = createCUDAAccelerator();
        // Testing square matrices
        final int size = 1024;
        Tensor2DF16 matrixA = Tensor2DF16.create(accelerator, size, size);
        Tensor2DF16 matrixB = Tensor2DF16.create(accelerator, size, size);
        Tensor2DF32 matrixC = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 matrixSeq = Tensor2DF32.create(accelerator, size, size);

        // Initialize matrices (A and B have the same size)
        Random r = new Random(19);
        for (int i = 0; i < size * size; i++) {
            matrixA.array(i, Float.floatToFloat16(r.nextFloat()));
            matrixB.array(i, Float.floatToFloat16(r.nextFloat()));
        }

        final int tm = 64;
        final int tn = 64;
        final int tk = 64;
        accelerator.compute((@Reflect Compute) computeContext -> {
            HATTileKernels.matmulWithSwizzling(computeContext, matrixA, matrixB, matrixC, tm, tn, tk, size, size);
        });

        runSequential(matrixA, matrixB, matrixSeq, size);
        checkResult(matrixSeq, matrixC);
    }

    @HatTest
    public void testTile07() {
        final int M = 1024;
        final int N = 64;
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        Tensor2DF16 matrixA = Tensor2DF16.create(accelerator, M, N);

        HATAsserts.assertEquals(M, matrixA.m());
        HATAsserts.assertEquals(N, matrixA.n());
    }

    @HatTest
    public void testTile08() {
        var accelerator = createCUDAAccelerator();

        final int size = Math.powExact(2, 12);
        final int tileSize = 64;

        final int numTiles = (size + tileSize - 1) / tileSize;

        TensorF32 input = TensorF32.create(accelerator, size);
        TensorF32 result = TensorF32.create(accelerator, numTiles);

        // fill input
        Random r = new Random(71);
        for (int k = 0; k < size; k++) {
            input.array(k, r.nextFloat(1));
        }

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.partialReduction(computeContext, input, result, tileSize));

        // Check CPU implementation
        float acc = 0.0f;
        for (int k = 0; k < size; k++) {
            acc += input.array(k);
        }

        // Sum-up the partial results
        float accResult = 0.0f;
        for (int k = 0; k < result.m(); k++) {
            accResult += result.array(k);
        }

        HATAsserts.assertEquals(acc, accResult, 0.01f);
    }

    @HatTest
    public void testTile09() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024;
        final int tileSize = 32 / 4;
        TensorF32 inputA = TensorF32.create(accelerator, size);
        TensorF32 inputB = TensorF32.create(accelerator, size);
        TensorF32 result = TensorF32.create(accelerator, size);
        initRandom(inputA);
        initRandom(inputB);

        // Invoking the kernel multiple times to check the code cache
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.vectorAddTileWithConstant(computeContext, inputA, inputB, result, tileSize));

        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals((inputA.array(i) + inputB.array(i)), result.array(i), 0.01f);
        }
    }

    @HatTest
    public void testTile10() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024;
        // We keep tileSize to 8 for simplification for the output checks
        final int tileSize = 8;
        TensorF32 input = TensorF32.create(accelerator, size);
        TensorF32 output = TensorF32.create(accelerator, size);
        initRandom(input);

        // Invoking the kernel multiple times to check the code cache
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.reshapeAndPermute01(computeContext, input, output, tileSize));

        // output must be identical to the input
        List<Integer> indicesAfterTransform = List.of(0, 2, 4, 6, 1, 3, 5, 7);
        for (int i = 0; i < size; i += tileSize) {
            for (int j = 0; j < tileSize; j++) {
                HATAsserts.assertEquals(input.array(i + indicesAfterTransform.get(j)), output.array(i + j), 0.01f);
            }
        }
    }

    @HatTest
    public void testTile11() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024;
        // We keep tileSize to 8 for simplification for the output checks
        final int tileSize = 8;
        TensorF32 input = TensorF32.create(accelerator, size);
        TensorF32 output = TensorF32.create(accelerator, size);
        initRandom(input);

        // Invoking the kernel multiple times to check the code cache
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.reshapeAndPermute02(computeContext, input, output, tileSize));

        // output must be identical to the input
        List<Integer> indicesAfterTransform = List.of(0, 4, 1, 5, 2, 6, 3, 7);
        for (int i = 0; i < size; i += tileSize) {
            for (int j = 0; j < tileSize; j++) {
                HATAsserts.assertEquals(input.array(i + indicesAfterTransform.get(j)), output.array(i + j), 0.01f);
            }
        }
    }

    @HatTest
    public void testTile12() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024;
        final int tileSize = 32;
        TensorF32 result = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.arangeTile(computeContext, result, tileSize));

        for (int i = 0; i < size; i += tileSize) {
            for (int j = 0; j < tileSize; j++) {
                HATAsserts.assertEquals(j, result.array(j + i), 0.001f);
            }
        }
    }

    @HatTest
    public void testTile13() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024;
        final int tileSize = 32;

        TensorF32 result = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.arangeTile02(computeContext, result, tileSize));

        for (int i = 0; i < size; i += tileSize) {
            for (int j = 0; j < tileSize; j++) {
                HATAsserts.assertEquals(j, result.array(j + i), 0.001f);
            }
        }
    }

    @HatTest
    public void testTile14() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024;
        final int tileSize = 32;

        TensorF32 result = TensorF32.create(accelerator, size);

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.arangeTile03(computeContext, result, tileSize));

        for (int i = 0; i < size; i += tileSize) {
            for (int j = 0; j < tileSize; j++) {
                HATAsserts.assertEquals(2 + j, result.array(j + i), 0.001f);
            }
        }
    }

    @HatTest
    public void testTile15() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024;
        final int tileSize = 32;

        TensorF32 result = TensorF32.create(accelerator, size);

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.arangeTile04(computeContext, result, tileSize));

        for (int i = 0; i < size; i += tileSize) {
            for (int j = 0; j < tileSize; j++) {
                HATAsserts.assertEquals(2 + 2 * j, result.array(j + i), 0.001f);
            }
        }
    }

    @HatTest
    public void testTile16() {
        var accelerator = createCUDAAccelerator();
        final int size = 1024;
        final int tileSize = 8;
        TensorF32 result = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.arangeTile05(computeContext, result, tileSize));
        for (int i = 0; i < size; i += tileSize) {
            for (int j = 0; j < tileSize; j++) {
                HATAsserts.assertEquals(7 + -1 * j, result.array(j + i), 0.001f);
            }
        }
    }

    @HatTest
    public void testTile17() {
        var accelerator = createCUDAAccelerator();
        final int size = 1024 * 16;
        final int tileSize = 64;
        TensorF32 result = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.initTileOne(computeContext, result, tileSize));
        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals(1.0f, result.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile18() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024;
        final int tileSize = 64;

        Tensor2DF32 result = Tensor2DF32.create(accelerator, size, size);

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.initTileOne2D(computeContext, result, tileSize));

        for (int i = 0; i < size * size; i++) {
            HATAsserts.assertEquals(1.0f, result.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile19() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024 * 16;
        final int tileSize = 64;

        TensorF16 result = TensorF16.create(accelerator, size);

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.initTileOneF16(computeContext, result, tileSize));

        for (int i = 0; i < size; i++) {
            short value = result.array(i);
            HATAsserts.assertEquals(1.0f, Float.float16ToFloat(value), 0.001f);
        }
    }

    @HatTest
    public void testTile20() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024;
        final int tileSize = 64;
        Tensor2DF16 result = Tensor2DF16.create(accelerator, size, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.initTileOne2DF16(computeContext, result, tileSize));
        for (int i = 0; i < size * size; i++) {
            short value = result.array(i);
            HATAsserts.assertEquals(1.0f, Float.float16ToFloat(value), 0.001f);
        }
    }

    @HatTest
    public void testTile21() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024;
        final int tileSize = 8;
        TensorF32 result = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.scalarSample(computeContext, result, tileSize));
        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals((float) i, result.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile22() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024;

        final int tileSize = 8;
        TensorF32 result = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.scalarSamples02(computeContext, result, tileSize));
        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals((float) i, result.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile23() {
        // Check 1D gather/scatter operations.

        var accelerator = createCUDAAccelerator();

        final int size = 1024;
        final int tileSize = 8;
        TensorF32 tensorA = TensorF32.create(accelerator, size);
        TensorF32 tensorB = TensorF32.create(accelerator, size);
        TensorF32 result = TensorF32.create(accelerator, size);

        for (int i = 0; i < tensorA.m(); i++) {
            tensorA.array(i, (float) i);
            tensorB.array(i, (float) (i + 1));
        }

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.sampleGatherScatter(computeContext, tensorA, tensorB, result, tileSize));
        for (int i = 0; i < size; i++) {
            float valA = tensorA.array(i);
            float valB = tensorB.array(i);
            HATAsserts.assertEquals(valA + valB, result.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile24() {
        var accelerator = createCUDAAccelerator();

        final int size = 1024;
        final int tileSizeM = 16;
        final int tileSizeN = 16;
        Tensor2DF32 a = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 result = Tensor2DF32.create(accelerator, size, size);
        initRandom(a);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.gatherScatter2D(computeContext, a, result, tileSizeM, tileSizeN));

        for (int i = 0; i < a.m(); i++) {
            for (int j = 0; j < a.n(); j++) {
                HATAsserts.assertEquals(a.array((long) i * size + j), result.array((long) j * size + i), 0.001f);
            }
        }
    }

    @HatTest
    public void testTile25() {
        var accelerator = createCUDAAccelerator();

        final int size = 256;
        final int tileSize = 8;
        Tensor2DF32 a = Tensor2DF32.create(accelerator, size, size);
        TensorF32 result = TensorF32.create(accelerator, size);
        Random r = new Random(71);
        for (int i = 0; i < a.m() * a.n(); i++) {
            a.array(i, r.nextFloat());
        }

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.gatherScatter2DScalar(computeContext, a, result, tileSize));

        for (int i = 0; i < a.m(); i++) {
            for (int j = 0; j < a.n(); j++) {
                // In this case, we address the input with a specific row (input[tileSize][j]), and store the result in output[j].
                // Thus:
                // result[j] = input[row][j]
                HATAsserts.assertEquals(a.array((long) tileSize * size + j), result.array(j), 0.001f);
            }
        }
    }

    @HatTest
    public void testTile26() {
        // Testing matrix transpose using 2D gather/scatters for non-square matrices

        var accelerator = createCUDAAccelerator();

        final int sizeM = 32;
        final int sizeN = 64;
        final int tileSizeM = 8;
        final int tileSizeN = 16;
        Tensor2DF32 a = Tensor2DF32.create(accelerator, sizeM, sizeN);
        Tensor2DF32 result = Tensor2DF32.create(accelerator, sizeN, sizeM);

        initRandom(a);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.gatherScatter2D(computeContext, a, result, tileSizeM, tileSizeN));

        for (int i = 0; i < a.m(); i++) {
            for (int j = 0; j < a.n(); j++) {
                HATAsserts.assertEquals(a.array((long) i * sizeN + j), result.array((long) j * sizeM + i), 0.001f);
            }
        }
    }

    @HatTest
    public void testTile27() {
        var accelerator = createCUDAAccelerator();

        final int sizeM = 256;
        final int sizeN = 1024;
        final int tileSize = 8;
        final int row = 4;

        // Tensor A with Shape(sizeM x sizeN)
        Tensor2DF32 a = Tensor2DF32.create(accelerator, sizeM, sizeN);

        // Tensor B with Shape (sizeM x (sizeN /2)
        Tensor2DF32 b = Tensor2DF32.create(accelerator, sizeM, sizeN / 2);

        // Result tensor with Shape(sizeM)
        TensorF32 result = TensorF32.create(accelerator, sizeM);

        initRandom(a);
        initRandom(b);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.twoGathers(computeContext, a, b, result, tileSize, row));

        for (int i = 0; i < a.m(); i++) {
            // The output must be: c[i] = a[row, i] + b[row, i]
            HATAsserts.assertEquals(a.array((long) row * sizeN + i) + b.array((long) (row * sizeN / 2) + i), result.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile28() {
        var accelerator = createCUDAAccelerator();

        final int sizeM = 1024;
        final int tileSize = 16;
        TensorF32 a = TensorF32.create(accelerator, sizeM);
        TensorF16 result = TensorF16.create(accelerator, sizeM);
        initRandom(a);

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.toTileKernel(computeContext, a, result, tileSize));

        for (int i = 0; i < a.m(); i++) {
            // The output must be: result[i] = input[i]
            HATAsserts.assertEquals(Float.floatToFloat16(a.array(i)), result.array(i));
        }
    }

    @HatTest
    public void testTile29() {
        var accelerator = createCUDAAccelerator();

        final int sizeM = 1024;
        final int tileSize = 16;
        TensorF16 a = TensorF16.create(accelerator, sizeM);
        TensorF32 result = TensorF32.create(accelerator, sizeM);
        initRandom(a);

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.toTileKernel2(computeContext, a, result, tileSize));

        for (int i = 0; i < a.m(); i++) {
            // The output must be: result[i] = input[i]
            HATAsserts.assertEquals(a.array(i), Float.floatToFloat16(result.array(i)));
        }
    }

    @HatTest
    public void testTile30() {
        var accelerator = createCUDAAccelerator();
        final int size = 1024;
        final int tileSize = 16;
        TensorF32 result = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testNumBlocks(computeContext, result, tileSize));
        final float r = (float) size / tileSize;
        for (int i = 0; i < result.m(); i++) {
            HATAsserts.assertEquals(r + (1 + 1), result.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile31() {
        var accelerator = createCUDAAccelerator();
        final int size = 128;
        final int tileSize = 16;
        TensorF32 input = TensorF32.create(accelerator, size);
        TensorF32 output = TensorF32.create(accelerator, size);
        TensorF32 outputPrep = TensorF32.create(accelerator, size);
        initRandomRange(input, -1, 1);
        initRandomRange(output, -10, 100);
        for (int i = 0; i < outputPrep.m(); i++) {
            outputPrep.array(i, output.array(i));
        }

        final int validRange = size / 2;
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.gatherWithMask(computeContext, input, output, validRange, tileSize));

        for (int i = 0; i < size; i++) {
            float expected = outputPrep.array(i);
            if ((i < validRange) && (input.array(i) > 0)) {
                expected = input.array(i);
            }
            HATAsserts.assertEquals(expected, output.array(i), 0.001f);
        }
    }

    public static void initRandom(TensorF32 input) {
        Random r = new Random(71);
        for (int i = 0; i < input.m(); i++) {
            input.array(i, r.nextFloat());
        }
    }

    public static void initRandomRange(TensorF32 input, float origin, float bound) {
        Random r = new Random(71);
        for (int i = 0; i < input.m(); i++) {
            input.array(i, r.nextFloat(origin, bound));
        }
    }

    public static void initRandom(Tensor2DF32 input) {
        Random r = new Random(71);
        for (int i = 0; i < input.m() * input.n(); i++) {
            input.array(i, r.nextFloat());
        }
    }

    public static void initRandom(TensorF16 input) {
        Random r = new Random(71);
        for (int i = 0; i < input.m(); i++) {
            input.array(i, Float.floatToFloat16(r.nextFloat()));
        }
    }

    public static Accelerator createCUDAAccelerator() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        TestUtils.checkAcceleratorIsSupported(accelerator);
        return accelerator;
    }

    private static void runSequential(Tensor2DF32 matrixA, Tensor2DF32 matrixB, Tensor2DF32 matrixC, final int size) {
        for (int i = 0; i < matrixA.m(); i++) {
            for (int j = 0; j < matrixB.n(); j++) {
                float sum = 0;
                for (int k = 0; k < matrixA.n(); k++) {
                    float a = matrixA.array((long) i * matrixA.n() + k);
                    float b = matrixB.array((long) k * matrixB.n() + j);
                    sum += a * b;
                }
                matrixC.array((long) i * size + j, sum);
            }
        }
    }

    private void checkResult(Tensor2DF32 expected, Tensor2DF32 actual) {
        HATAsserts.assertEquals(expected.m(), actual.m());
        HATAsserts.assertEquals(expected.n(), actual.n());
        for (int i = 0; i < expected.m(); i++) {
            for (int j = 0; j < expected.n(); j++) {
                HATAsserts.assertEquals(expected.array((long) i * actual.n() + j), actual.array((long) i * actual.n() + j), 0.01f);
            }
        }
    }

    private static void runSequential(Tensor2DF16 matrixA, Tensor2DF16 matrixB, Tensor2DF32 matrixC, final int size) {
        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                float sum = 0;
                for (int k = 0; k < size; k++) {
                    short a = matrixA.array((long) i * size + k);
                    short b = matrixB.array((long) k * size + j);
                    sum += Float.float16ToFloat(a) * Float.float16ToFloat(b);
                }
                matrixC.array((long) i * size + j, sum);
            }
        }
    }
}

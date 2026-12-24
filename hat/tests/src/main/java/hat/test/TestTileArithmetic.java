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

import hat.Accelerator.Compute;
import hat.buffer.Tensor2DF32;
import hat.buffer.TensorF16;
import hat.buffer.TensorF32;
import hat.test.annotation.HatTest;
import hat.test.exceptions.HATAsserts;
import hat.types.F16;
import jdk.incubator.code.Reflect;

import java.util.Random;
import java.util.stream.IntStream;

public class TestTileArithmetic {

    @HatTest
    public void testTile01() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 4;
        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        TestTileAPI.initRandom(input);

        // Compute max value per row
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testMax(computeContext, input, output));

        for (int i = 0; i < size; i++) {
            float max = Float.MIN_VALUE;
            for (int j = 0; j < size; j++) {
                max = Math.max(max, input.array(i * size + j));
            }
            HATAsserts.assertEquals(max, output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile02() {
        var accelerator = TestTileAPI.createCUDAAccelerator();

        final int size = 1024;
        final int size2 = 512;
        final int tileSize = 16;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size2);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        TestTileAPI.initRandom(input);

        // Compute max value per row
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testMax2(computeContext, input, output, tileSize));

        for (int i = 0; i < input.m(); i++) {
            float max = Float.MIN_VALUE;
            for (int j = 0; j < input.n(); j++) {
                max = Math.max(max, input.array(i * input.n() + j));
            }
            HATAsserts.assertEquals(max, output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile03() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 2;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testMax3(computeContext, output));
        HATAsserts.assertEquals(3, output.array(0), 0.0001f);
        HATAsserts.assertEquals(7, output.array(1), 0.0001f);
    }

    @HatTest
    public void testTile04() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 1;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testMax4(computeContext, output));
        HATAsserts.assertEquals(7, output.array(0), 0.0001f);
    }

    @HatTest
    public void testTile05() {
        var accelerator = TestTileAPI.createCUDAAccelerator();

        final int size = 4;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        TestTileAPI.initRandom(input);

        // Compute max value per row
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testMax5(computeContext, input, output));

        for (int i = 0; i < size; i++) {
            float max = Float.MIN_VALUE;
            for (int j = 0; j < size; j++) {
                max = Math.max(max, input.array(i * size + j));
            }
            HATAsserts.assertEquals(max, output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile06() {
        // This is not a valid test, since we declare axes before the max call.
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 4;
        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        TestTileAPI.initRandom(input);
        try {
            accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testMax6(computeContext, input, output));
            HATAsserts.assertTrue(false);
        } catch (RuntimeException e) {
            HATAsserts.assertTrue(e.getCause() instanceof IllegalStateException);
        }
    }

    @HatTest
    public void testTile07() {
        var accelerator = TestTileAPI.createCUDAAccelerator();

        final int size = 4;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        TestTileAPI.initRandom(input);

        // Compute the min value per row of the input 2D Tensor
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testMin1(computeContext, input, output));

        for (int i = 0; i < size; i++) {
            float min = Float.MAX_VALUE;
            for (int j = 0; j < size; j++) {
                min = Math.min(min, input.array(i * size + j));
            }
            HATAsserts.assertEquals(min, output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile08() {
        var accelerator = TestTileAPI.createCUDAAccelerator();

        final int size = 1024;
        final int size2 = 512;
        final int tileSize = 16;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size2);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        TestTileAPI.initRandom(input);

        // Compute max value per row
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testMin2(computeContext, input, output, tileSize));

        for (int i = 0; i < input.m(); i++) {
            float minValue = Float.MAX_VALUE;
            for (int j = 0; j < input.n(); j++) {
                minValue = Math.min(minValue, input.array(i * input.n() + j));
            }
            HATAsserts.assertEquals(minValue, output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile09() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 2;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testMin3(computeContext, output));
        HATAsserts.assertEquals(0, output.array(0), 0.0001f);
        HATAsserts.assertEquals(4, output.array(1), 0.0001f);
    }

    @HatTest
    public void testTile10() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 1;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testMin4(computeContext, output));
        HATAsserts.assertEquals(0, output.array(0), 0.0001f);
    }

    @HatTest
    public void testTile11() {
        var accelerator = TestTileAPI.createCUDAAccelerator();

        final int size = 4;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        TestTileAPI.initRandom(input);

        // Compute max value per row
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testMin5(computeContext, input, output));

        for (int i = 0; i < size; i++) {
            float minValue = Float.MAX_VALUE;
            for (int j = 0; j < size; j++) {
                minValue = Math.min(minValue, input.array(i * size + j));
            }
            HATAsserts.assertEquals(minValue, output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile12() {
        var accelerator = TestTileAPI.createCUDAAccelerator();

        final int size = 4;
        final int rowsPerTile = 2;
        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size);
        TensorF32 output = TensorF32.create(accelerator, size);
        TestTileAPI.initRandom(input);

        // Compute the sum for a tile
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testSum1(computeContext, input, output, rowsPerTile));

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

    @HatTest
    public void testTile13() {
        var accelerator = TestTileAPI.createCUDAAccelerator();

        final int size = 1024;
        final int size2 = 512;
        final int tileSize = 16;

        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, size2);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, 1);
        TestTileAPI.initRandom(input);

        // Compute the sum value per row of an input tensor
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testSum2(computeContext, input, output, tileSize));

        for (int i = 0; i < input.m(); i++) {
            float sumValue = 0.0f;
            for (int j = 0; j < input.n(); j++) {
                sumValue += input.array(i * input.n() + j);
            }
            HATAsserts.assertEquals(sumValue, output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile14() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 2;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testSum3(computeContext, output));
        HATAsserts.assertEquals(6, output.array(0), 0.0001f);
        HATAsserts.assertEquals(22, output.array(1), 0.0001f);
    }

    @HatTest
    public void testTile48() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 16;
        final int tileSize = 16;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testExp1(computeContext, output, tileSize));

        // We process only one tile in the parallel kernel for this test
        for (int i = 0; i < tileSize; i++) {
            HATAsserts.assertEquals(1.0f, output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile15() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 1024;
        final int tileSize = 16;
        TensorF32 input = TensorF32.create(accelerator, size);
        TensorF32 output = TensorF32.create(accelerator, size);
        TestTileAPI.initRandom(input);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testExp2(computeContext, input, output, tileSize));
        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals(Math.exp(input.array(i)), output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile16() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 4096;
        final int tileSize = 16;
        TensorF32 input = TensorF32.create(accelerator, size);
        TensorF32 output = TensorF32.create(accelerator, size);
        TestTileAPI.initRandom(input);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.testEx3(computeContext, input, output, tileSize));
        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals(Math.pow(2, input.array(i)), output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile17() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 512;
        final int tileSize = 16;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.trueDiv1(computeContext, output, tileSize));
        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals((i / 2.0f), output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile18() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 512;
        final int N = 16;
        final int tileSize = 16;
        Tensor2DF32 input = Tensor2DF32.create(accelerator, size, N);
        Tensor2DF32 output = Tensor2DF32.create(accelerator, size, N);
        TestTileAPI.initRandom(input);

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.softmax(computeContext, input, output, tileSize));

        Tensor2DF32 seq = Tensor2DF32.create(accelerator, size, N);
        computeSoftmax(input, seq);

        for (int i = 0; i < size; i++) {
            for (int j = 0; j < N; j++) {
                HATAsserts.assertEquals(seq.array(i * N + j), output.array(i * N + j), 0.001f);
            }
        }
    }

    @HatTest
    public void testTile19() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 2048;
        final int tileSize = 16;
        TensorF32 inputA = TensorF32.create(accelerator, size);
        TensorF32 inputB = TensorF32.create(accelerator, size);
        TestTileAPI.initRandomRange(inputA, 11.0f, 100.0f);
        TestTileAPI.initRandomRange(inputB, -100.0f, 0.0f);

        TensorF32 output = TensorF32.create(accelerator, size);

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.where1(computeContext, inputA, inputB, output, tileSize));

        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals(inputB.array(i), output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile20() {
        // Where check with split half/half within the same tensor
        var accelerator = TestTileAPI.createCUDAAccelerator();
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

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.where1(computeContext, inputA, inputB, output, tileSize));

        for (int i = 0; i < size; i++) {
            float actual = inputB.array(i);
            if (i < size / 2) {
                actual = inputA.array(i);
            }
            HATAsserts.assertEquals(actual, output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile21() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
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

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.vectorMulTile(computeContext, inputA, inputB, result, tileSize));

        IntStream.range(0, size).forEach(i -> {
            var a = Float.float16ToFloat(inputA.array(i));
            var b = Float.float16ToFloat(inputB.array(i));
            HATAsserts.assertEquals(a * b, Float.float16ToFloat(result.array(i)), 0.001f);
        });
    }

    @HatTest
    public void testTile22() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = Math.powExact(2, 10);
        final int tileSize = 128;
        TensorF16 inputA = TensorF16.create(accelerator, size);
        TensorF16 result = TensorF16.create(accelerator, size);

        // Fill data
        Random r = new Random(71);
        for (int i = 0; i < size; i++) {
            inputA.array(i, F16.floatToF16(r.nextFloat()).value());
        }

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.vectorSqrt(computeContext, inputA, result, tileSize));

        IntStream.range(0, size).forEach(i -> {
            var a = Float.float16ToFloat(inputA.array(i));
            HATAsserts.assertEquals(Math.sqrt(a), Float.float16ToFloat(result.array(i)), 0.001f);
        });
    }

    @HatTest
    public void testTile23() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = Math.powExact(2, 10);
        final int tileSize = 128;
        TensorF16 inputA = TensorF16.create(accelerator, size);
        TensorF16 result = TensorF16.create(accelerator, size);

        // Fill data
        Random r = new Random(71);
        for (int i = 0; i < size; i++) {
            inputA.array(i, F16.floatToF16(r.nextFloat()).value());
        }

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.vectorRsqrt(computeContext, inputA, result, tileSize));

        IntStream.range(0, size).forEach(i -> {
            var a = Float.float16ToFloat(inputA.array(i));
            var f = Float.floatToFloat16(1 / (float) Math.sqrt(a));
            HATAsserts.assertEquals((f), result.array(i), 0.01f);
        });
    }

    @HatTest
    public void testTile24() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = Math.powExact(2, 10);
        final int tileSize = 128;
        TensorF16 inputA = TensorF16.create(accelerator, size);
        TensorF16 result = TensorF16.create(accelerator, size);

        // Fill data
        Random r = new Random(71);
        for (int i = 0; i < size; i++) {
            inputA.array(i, F16.floatToF16(r.nextFloat()).value());
        }

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.vectorLog(computeContext, inputA, result, tileSize));

        IntStream.range(0, size).forEach(i -> {
            var a = Float.float16ToFloat(inputA.array(i));
            HATAsserts.assertEquals(Math.log(a), Float.float16ToFloat(result.array(i)), 0.01f);
        });
    }

    @HatTest
    public void testTile25() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = Math.powExact(2, 10);
        final int tileSize = 128;
        TensorF16 inputA = TensorF16.create(accelerator, size);
        TensorF16 result = TensorF16.create(accelerator, size);

        // Fill data
        Random r = new Random(71);
        for (int i = 0; i < size; i++) {
            inputA.array(i, F16.floatToF16(r.nextFloat()).value());
        }

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.vectorLog2(computeContext, inputA, result, tileSize));

        IntStream.range(0, size).forEach(i -> {
            var a = Float.float16ToFloat(inputA.array(i));
            HATAsserts.assertEquals((Math.log(a) / Math.log(2.0)), Float.float16ToFloat(result.array(i)), 0.01f);
        });
    }

    @HatTest
    public void testTile26() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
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

        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.tilePrecedence(computeContext, inputA, inputB, result, tileSize));

        IntStream.range(0, size).forEach(i -> {
            var a = Float.float16ToFloat(inputA.array(i));
            var b = Float.float16ToFloat(inputB.array(i));
            var o = (a + b) * (b - a);
            HATAsserts.assertEquals(o, Float.float16ToFloat(result.array(i)), 0.001f);
        });
    }

    @HatTest
    public void testTile27() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 512;
        final int tileSize = 16;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.trueDivRounding(computeContext, output, tileSize));
        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals((i / 2.0f), output.array(i), 0.001f);
        }
    }

    @HatTest
    public void testTile28() {
        var accelerator = TestTileAPI.createCUDAAccelerator();
        final int size = 512;
        final int tileSize = 16;
        TensorF32 output = TensorF32.create(accelerator, size);
        accelerator.compute((@Reflect Compute) computeContext -> HATTileKernels.rounding2(computeContext, output, tileSize));
        for (int i = 0; i < size; i++) {
            HATAsserts.assertEquals((i * 2.0f), output.array(i), 0.001f);
        }
    }

    // Method extracted from FlashAttention sequential test
    private static void computeSoftmax(Tensor2DF32 input, Tensor2DF32 output) {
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

}

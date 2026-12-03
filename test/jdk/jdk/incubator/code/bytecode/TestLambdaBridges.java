/*
 * Copyright (c) 2026, Oracle and/or its affiliates. All rights reserved.
 * DO NOT ALTER OR REMOVE COPYRIGHT NOTICES OR THIS FILE HEADER.
 *
 * This code is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License version 2 only, as
 * published by the Free Software Foundation.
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

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;
import jdk.incubator.code.Reflect;
import jdk.incubator.code.Op;
import jdk.incubator.code.bytecode.BytecodeGenerator;
import jdk.incubator.code.dialect.core.CoreOp;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

/*
 * @test
 * @bug 8397449
 * @modules jdk.incubator.code
 * @enablePreview
 * @run junit TestLambdaBridges
 */
public class TestLambdaBridges {

    public interface Marker {}
    public interface A { Object m(); }
    public interface B { Integer m(); }

    @Reflect
    public static A intersection() {
        return (A & B & Marker) () -> 42;
    }

    @Test
    public void testIntersection() throws Throwable {
        Method m = TestLambdaBridges.class.getDeclaredMethod("intersection");
        CoreOp.FuncOp model = Op.ofMethod(m).orElseThrow();
        MethodHandle handle = BytecodeGenerator.generate(MethodHandles.lookup(), model);
        Assertions.assertEquals(intersection().m(), ((A) handle.invoke()).m());
        Assertions.assertEquals(((B) intersection()).m(), ((B) handle.invoke()).m());
        Assertions.assertInstanceOf(Marker.class, intersection());
        Assertions.assertInstanceOf(Marker.class, handle.invoke());
    }

    public interface C extends A { Integer m(); }

    @Reflect
    public static C covariant() {
        return () -> 42;
    }

    @Test
    public void testCovariant() throws Throwable {
        Method m = TestLambdaBridges.class.getDeclaredMethod("covariant");
        CoreOp.FuncOp model = Op.ofMethod(m).orElseThrow();
        MethodHandle handle = BytecodeGenerator.generate(MethodHandles.lookup(), model);
        Assertions.assertEquals(covariant().m(), ((C) handle.invoke()).m());
        Assertions.assertEquals(((A) covariant()).m(), ((A) handle.invoke()).m());
    }

    public interface D extends A, B { Integer m(); }

    @Reflect
    public static D existing() {
        return () -> 42;
    }

    @Test
    public void testExisting() throws Throwable {
        Method m = TestLambdaBridges.class.getDeclaredMethod("existing");
        CoreOp.FuncOp model = Op.ofMethod(m).orElseThrow();
        MethodHandle handle = BytecodeGenerator.generate(MethodHandles.lookup(), model);
        Assertions.assertEquals(existing().m(), ((D) handle.invoke()).m());
        Assertions.assertEquals(((A) existing()).m(), ((A) handle.invoke()).m());
        Assertions.assertEquals(((B) existing()).m(), ((B) handle.invoke()).m());
        Assertions.assertEquals(
                Stream.of(existing().getClass().getDeclaredMethods())
                      .filter(mth -> mth.getName().equals("m") && mth.getParameterCount() == 0)
                      .toList().size(),
                Stream.of(handle.invoke().getClass().getDeclaredMethods())
                      .filter(mth -> mth.getName().equals("m") && mth.getParameterCount() == 0)
                       .toList().size());
    }

    public interface E<T> { T m(); }
    public interface F extends E<Integer>, B {}

    @Reflect
    public static F erased() {
        return () -> 42;
    }

    @Test
    public void testErased() throws Throwable {
        Method m = TestLambdaBridges.class.getDeclaredMethod("erased");
        CoreOp.FuncOp model = Op.ofMethod(m).orElseThrow();
        MethodHandle handle = BytecodeGenerator.generate(MethodHandles.lookup(), model);
        Assertions.assertEquals(erased().m(), ((F) handle.invoke()).m());
        Assertions.assertEquals(((B) erased()).m(), ((B) handle.invoke()).m());
        Assertions.assertEquals(((E) erased()).m(), ((E) handle.invoke()).m());
    }

    public interface G extends E<Integer> { Integer m(); }
    public interface H extends C, G {}

    @Reflect
    public static H conflicting() {
        return () -> 42;
    }

    @Test
    public void testConflicting() throws Throwable {
        Method m = TestLambdaBridges.class.getDeclaredMethod("conflicting");
        CoreOp.FuncOp model = Op.ofMethod(m).orElseThrow();
        MethodHandle handle = BytecodeGenerator.generate(MethodHandles.lookup(), model);
        Assertions.assertEquals(conflicting().m(), ((H) handle.invoke()).m());
        Assertions.assertEquals(((A) conflicting()).m(), ((A) handle.invoke()).m());
        Assertions.assertEquals(((E<?>) conflicting()).m(), ((E<?>) handle.invoke()).m());
    }

    public interface I<T> {
        Integer m(T t);
        default Integer m(List<String> l) {
            return 0;
        }
    }

    @Reflect
    public static I<List<String>> overriding() {
        return t -> 42;
    }

    @Test
    public void testOverriding() throws Throwable {
        Method m = TestLambdaBridges.class.getDeclaredMethod("overriding");
        CoreOp.FuncOp model = Op.ofMethod(m).orElseThrow();
        MethodHandle handle = BytecodeGenerator.generate(MethodHandles.lookup(), model);
        Assertions.assertEquals(((I<?>)overriding()).m(List.of()), ((I<?>) handle.invoke()).m(List.of()));
    }

    @Reflect
    public static I<ArrayList<String>> unrelated() {
        return t -> 42;
    }

    @Test
    public void testUrelated() throws Throwable {
        Method m = TestLambdaBridges.class.getDeclaredMethod("unrelated");
        CoreOp.FuncOp model = Op.ofMethod(m).orElseThrow();
        MethodHandle handle = BytecodeGenerator.generate(MethodHandles.lookup(), model);
        Assertions.assertEquals(((I<?>)unrelated()).m(new ArrayList<>()), ((I<?>) handle.invoke()).m(new ArrayList<>()));
    }

    @Reflect
    public static I<List> raw() {
        return t -> 42;
    }

    @Test
    public void testRaw() throws Throwable {
        Method m = TestLambdaBridges.class.getDeclaredMethod("raw");
        CoreOp.FuncOp model = Op.ofMethod(m).orElseThrow();
        MethodHandle handle = BytecodeGenerator.generate(MethodHandles.lookup(), model);
        Assertions.assertEquals(((I<?>)raw()).m(List.of()), ((I<?>) handle.invoke()).m(List.of()));
    }

    public interface J<T> {
        int m(T t);
    }

    public interface K<T> extends J<List<T>> {
        default int m(List<?> l) {
            return 0;
        }
    }

    private static <T> K<T> m(List<T> l, K<T> k) {
        return k;
    }

    @Reflect
    public static K<?> nestedCapture() {
        List<?> l = List.of(1);
        return m(l, x -> 42);
    }

    @Test
    public void testNestedCapture() throws Throwable {
        Method m = TestLambdaBridges.class.getDeclaredMethod("nestedCapture");
        CoreOp.FuncOp model = Op.ofMethod(m).orElseThrow();
        MethodHandle handle = BytecodeGenerator.generate(MethodHandles.lookup(), model);
        List<?> l = List.of(1);
        Assertions.assertEquals(nestedCapture().m(l), ((K<?>) handle.invoke()).m(l));
    }
}

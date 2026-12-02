/*
 * Copyright (c) 2024, 2026, Oracle and/or its affiliates. All rights reserved.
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

import jdk.incubator.code.Block;
import jdk.incubator.code.Body;
import jdk.incubator.code.CodeTransformer;
import jdk.incubator.code.CodeType;
import jdk.incubator.code.Op;
import jdk.incubator.code.Reflect;
import jdk.incubator.code.dialect.core.CoreType;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import java.lang.invoke.MethodHandles;
import java.lang.reflect.Method;
import java.util.List;
import java.util.Optional;
import java.util.stream.Stream;

import static jdk.incubator.code.dialect.core.CoreOp.*;
import static jdk.incubator.code.dialect.java.JavaOp.*;
import static jdk.incubator.code.dialect.java.JavaType.*;

/*
 * @test
 * @modules jdk.incubator.code
 * @library lib
 * @run junit TestPatterns2
 * @run main Unreflect TestPatterns2
 * @run junit TestPatterns2
 * @enablePreview */
public class TestPatterns2 {

    record R<T extends Number> (T n) {}

    @Reflect
    static boolean f(Object o) {
        return o instanceof R(Integer i);
    }

    @Test
    void test() {

        FuncOp f = getFuncOp("f");
        System.out.println(f.toText());

        FuncOp lf = f.transform(CodeTransformer.LOWERING_TRANSFORMER);
        System.out.println(lf.toText());

        R[] args = {new R(1), new R(2d)};
        for (R arg : args) {
            Assertions.assertEquals(f(arg), Interpreter.invoke(MethodHandles.lookup(), lf, arg));
        }
    }

    private record LoweringCase(CodeType sourceType, CodeType targetType, boolean isAllowed) {}
    static List<LoweringCase> loweringCases = List.of(
            new LoweringCase(INT, INT, true),
            new LoweringCase(INT, LONG, false),
            new LoweringCase(INT, J_L_INTEGER, false),
            new LoweringCase(J_L_OBJECT, J_L_STRING, true),
            new LoweringCase(J_L_OBJECT, INT, false),
            new LoweringCase(J_L_OBJECT, BYTE_ARRAY, true)
    );

    static FuncOp buildMatchOp(CodeType sourceType, CodeType targetType) {
        return func("patternMatching", CoreType.functionType(BOOLEAN, sourceType))
                .body(b -> {
                    Block.Parameter v = b.parameters().getFirst();

                    Body.Builder patternBody = Body.Builder.of(b.parentBody(), CoreType.functionType(Pattern.bindingType(targetType)));
                    Op.Result typePattern = patternBody.entryBlock().add(typePattern(targetType, ""));
                    patternBody.entryBlock().add(core_yield(typePattern));

                    Body.Builder matchBody = Body.Builder.of(b.parentBody(), CoreType.functionType(VOID, targetType));
                    matchBody.entryBlock().add(core_yield());

                    Op.Result matchOp = b.add(match(v, patternBody, matchBody));
                    b.add(return_(matchOp));
                });
    }

    @Test
    void testLoweringMatchOp() {
        for (LoweringCase lc :loweringCases) {
            FuncOp model = buildMatchOp(lc.sourceType, lc.targetType);
            try {
                model.transform(CodeTransformer.LOWERING_TRANSFORMER);
            } catch (Exception e) {
                Assertions.assertFalse(lc.isAllowed);
            }
        }
    }

    static FuncOp getFuncOp(String name) {
        Optional<Method> om = Stream.of(TestPatterns2.class.getDeclaredMethods())
                .filter(m -> m.getName().equals(name))
                .findFirst();

        Method m = om.get();
        return Op.ofMethod(m).get();
    }
}

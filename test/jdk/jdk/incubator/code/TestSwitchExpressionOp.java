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

import jdk.incubator.code.Body;
import jdk.incubator.code.CodeTransformer;
import jdk.incubator.code.Op;
import jdk.incubator.code.Reflect;
import jdk.incubator.code.dialect.core.CoreOp;
import jdk.incubator.code.dialect.java.JavaOp;
import jdk.incubator.code.extern.OpParser;
import jdk.incubator.code.extern.OpWriter;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.io.IOException;
import java.io.OutputStream;
import java.io.StringWriter;
import java.lang.invoke.MethodHandles;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.*;
import java.util.stream.Stream;

/*
 * @test
 * @modules jdk.incubator.code
 * @library lib
 * @run junit TestSwitchExpressionOp
 * @run main Unreflect TestSwitchExpressionOp
 * @run junit TestSwitchExpressionOp
 */
public class TestSwitchExpressionOp {

    @Reflect
    static Object switchWithBlock(String r) {
        return switch (r) {
            case "FOO" : {
                System.out.println("FOO");
            }
            {
                yield "FOO";
            }
            default : yield "";
        };
    }
    @Test
    void testSwitchWithBlock() {
        CoreOp.FuncOp model = getCodeModel("switchWithBlock");
        for (String s : new String[]{"FOO", "BAR"}) {
            Assertions.assertEquals(switchWithBlock(s), Interpreter.invoke(MethodHandles.lookup(), model,s));
        }
    }

    @Test
    void testCasePatternGuard() {
        CoreOp.FuncOp model = getCodeModel("casePatternGuard");
        CoreOp.FuncOp lmodel = lower("casePatternGuard");
        Object[] args = {"c++", "java", new R(8), new R(2L), new R(3f), new R(4.0)};
        for (Object arg : args) {
            Assertions.assertEquals(casePatternGuard(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(casePatternGuard(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }
    @Reflect
    static String casePatternGuard(Object obj) {
        return switch (obj) {
            case String s when s.length() > 3 -> "str with length > %d".formatted(s.length());
            case R(Number n) when n.getClass().equals(Double.class) -> "R(Double)";
            default -> "else";
        };
    }

    @Test
    void testCaseRecordPattern() {
        // @@@ new R(null) must match the pattern R(Number c), but it doesn't
        // @@@ test with generic record
        CoreOp.FuncOp lmodel = lower("caseRecordPattern");
        Object[] args = {new R(8), new R(1.0), new R(2L), "abc"};
        for (Object arg : args) {
            Assertions.assertEquals(caseRecordPattern(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
        }
    }
    record R(Number n) {}
    @Reflect
    static String caseRecordPattern(Object o) {
        return switch (o) {
            case R(Number _) -> "R(_)";
            default -> "else";
        };
    }
    @Test
    void testCaseTypePattern() {
        CoreOp.FuncOp model = getCodeModel("caseTypePattern");
        CoreOp.FuncOp lmodel = lower("caseTypePattern");
        Object[] args = {"str", new ArrayList<>(), new int[]{}, new Stack[][]{}, new Collection[][][]{}, 8, 'x'};
        for (Object arg : args) {
            Assertions.assertEquals(caseTypePattern(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(caseTypePattern(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }
    @Reflect
    static String caseTypePattern(Object o) {
        return switch (o) {
            case String _ -> "String"; // class
            case RandomAccess _ -> "RandomAccess"; // interface
            case int[] _ -> "int[]"; // array primitive
            case Stack[][] _ -> "Stack[][]"; // array class
            case Collection[][][] _ -> "Collection[][][]"; // array interface
            case final Number n -> "Number"; // final modifier
            default -> "something else";
        };
    }

    @Test
    void testCasePatternWithCaseConstant() {
        CoreOp.FuncOp model = getCodeModel("casePatternWithCaseConstant");
        CoreOp.FuncOp lmodel = lower("casePatternWithCaseConstant");
        int[] args = {42, 43, -44, 0};
        for (int arg : args) {
            Assertions.assertEquals(casePatternWithCaseConstant(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(casePatternWithCaseConstant(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    static String casePatternWithCaseConstant(Integer a) {
        return switch (a) {
            case 42 -> "forty two";
            case Integer i when i > 0 -> "positive int";
            case Integer i when i < 0 -> "negative int";
            default -> "zero";
        };
    }

    @Test
    void testCasePatternMultiLabel() {
        CoreOp.FuncOp model = getCodeModel("casePatternMultiLabel");
        CoreOp.FuncOp lmodel = lower("casePatternMultiLabel");
        Object[] args = {(byte) 1, (short) 2, 'A', 3, 4L, 5f, 6d, true, "str"};
        for (Object arg : args) {
            Assertions.assertEquals(casePatternMultiLabel(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(casePatternMultiLabel(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    private static String casePatternMultiLabel(Object o) {
        return switch (o) {
            case Integer _, Long _, Character _, Byte _, Short _-> "integral type";
            default -> "non integral type";
        };
    }

    @Test
    void testCasePatternThrow() {
        CoreOp.FuncOp model = getCodeModel("casePatternThrow");
        CoreOp.FuncOp lmodel = lower("casePatternThrow");

        Object[] args = {Byte.MAX_VALUE, Short.MIN_VALUE, 0, 1L, 11f, 22d};
        for (Object arg : args) {
            Assertions.assertThrows(IllegalArgumentException.class, () -> Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertThrows(IllegalArgumentException.class, () -> Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }

        Object[] args2 = {"abc", List.of()};
        for (Object arg : args2) {
            Assertions.assertEquals(casePatternThrow(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(casePatternThrow(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    private static String casePatternThrow(Object o) {
        return switch (o) {
            case Number n -> throw new IllegalArgumentException();
            case String s -> "a string";
            default -> o.getClass().getName();
        };
    }

    @Test
    void testCasePatternBehaviorIsSyntaxIndependent() {
        CoreOp.FuncOp ruleExpression = getCodeModel("casePatternRuleExpression");
        CoreOp.FuncOp ruleBlock = getCodeModel("casePatternRuleBlock");
        CoreOp.FuncOp statement = getCodeModel("casePatternStatement");
        CoreOp.FuncOp lRuleExpression = lower("casePatternRuleExpression");
        CoreOp.FuncOp lRuleBlock = lower("casePatternRuleBlock");
        CoreOp.FuncOp lStatement = lower("casePatternStatement");

        Object[] args = {1, "2", 3L};

        for (Object arg : args) {
            Assertions.assertEquals(Interpreter.invoke(MethodHandles.lookup(), ruleBlock, arg),
                    Interpreter.invoke(MethodHandles.lookup(), ruleExpression, arg));
            Assertions.assertEquals(Interpreter.invoke(MethodHandles.lookup(), statement, arg),
                    Interpreter.invoke(MethodHandles.lookup(), ruleExpression, arg));

            Assertions.assertEquals(Interpreter.invoke(MethodHandles.lookup(), lRuleBlock, arg),
                    Interpreter.invoke(MethodHandles.lookup(), lRuleExpression, arg));
            Assertions.assertEquals(Interpreter.invoke(MethodHandles.lookup(), lStatement, arg),
                    Interpreter.invoke(MethodHandles.lookup(), lRuleExpression, arg));
        }
    }

    @Reflect
    private static String casePatternRuleExpression(Object o) {
        return switch (o) {
            case Integer i -> "integer";
            case String s -> "string";
            default -> "not integer nor string";
        };
    }

    @Reflect
    private static String casePatternRuleBlock(Object o) {
        return switch (o) {
            case Integer i -> {
                yield "integer";
            }
            case String s -> {
                yield "string";
            }
            default -> {
                yield "not integer nor string";
            }
        };
    }

    @Reflect
    private static String casePatternStatement(Object o) {
        return switch (o) {
            case Integer i: yield "integer";
            case String s: yield "string";
            default: yield "not integer nor string";
        };
    }

    @Test
    void testCaseConstantOtherKindsOfExpr() {
        CoreOp.FuncOp model = getCodeModel("caseConstantOtherKindsOfExpr");
        CoreOp.FuncOp lmodel = lower("caseConstantOtherKindsOfExpr");
        for (int i = 0; i < 14; i++) {
            Assertions.assertEquals(caseConstantOtherKindsOfExpr(i), Interpreter.invoke(MethodHandles.lookup(), lmodel, i));
            Assertions.assertEquals(caseConstantOtherKindsOfExpr(i), Interpreter.invoke(MethodHandles.lookup(), model, i));
        }
    }

    static class Constants {
        static final int c1 = 12;
    }

    @Reflect
    private static String caseConstantOtherKindsOfExpr(int i) {
        final int eleven = 11;
        return switch (i) {
            case 1 & 0xF -> "1";
            case 4>>1 -> "2";
            case (int) 3L -> "3";
            case 2<<1 -> "4";
            case 10 / 2 -> "5";
            case 12 - 6 -> "6";
            case 3 + 4 -> "7";
            case 2 * 2 * 2 -> "8";
            case 8 | 1 -> "9";
            case (10) -> "10";
            case eleven -> "11";
            case Constants.c1 -> String.valueOf(Constants.c1);
            case 1 > 0 ? 13 : 133 -> "13";
            default -> "an int";
        };
    }

    @Test
    void testCaseConstantEnum() {
        CoreOp.FuncOp model = getCodeModel("caseConstantEnum");
        CoreOp.FuncOp lmodel = lower("caseConstantEnum");
        for (Day day : Day.values()) {
            Assertions.assertEquals(caseConstantEnum(day), Interpreter.invoke(MethodHandles.lookup(), lmodel, day));
            Assertions.assertEquals(caseConstantEnum(day), Interpreter.invoke(MethodHandles.lookup(), model, day));
        }
    }

    enum Day {
        MON, TUE, WED, THU, FRI, SAT, SUN
    }

    @Reflect
    private static int caseConstantEnum(Day d) {
        return switch (d) {
            case MON, FRI, SUN -> 6;
            case TUE -> 7;
            case THU, SAT -> 8;
            case WED -> 9;
        };
    }

    @Test
    void testCaseConstantEnumWithDefaultFallThrough() {
        CoreOp.FuncOp model = getCodeModel("caseConstantEnumWithDefaultFallThrough");
        CoreOp.FuncOp lmodel = lower("caseConstantEnumWithDefaultFallThrough");
        for (Day day : Day.values()) {
            Assertions.assertEquals(caseConstantEnumWithDefaultFallThrough(day),
                    Interpreter.invoke(MethodHandles.lookup(), lmodel, day));
            Assertions.assertEquals(caseConstantEnumWithDefaultFallThrough(day),
                    Interpreter.invoke(MethodHandles.lookup(), model, day));
        }
    }

    @Reflect
    private static int caseConstantEnumWithDefaultFallThrough(Day d) {
        return switch (d) {
            case MON, FRI, SUN: yield 0;
            case TUE:
            default:
            case WED: yield 1;
        };
    }

    @Test
    void testCaseConstantFallThrough() {
        CoreOp.FuncOp model = getCodeModel("caseConstantFallThrough");
        CoreOp.FuncOp lmodel = lower("caseConstantFallThrough");
        char[] args = {'A', 'B', 'C'};
        for (char arg : args) {
            Assertions.assertEquals(caseConstantFallThrough(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(caseConstantFallThrough(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    private static String caseConstantFallThrough(char c) {
        return switch (c) {
            case 'A':
            case 'B':
                yield "A or B";
            default:
                yield "Neither A nor B";
        };
    }

    @Test
    void testCaseConstantNullAndDefault() {
        CoreOp.FuncOp model = getCodeModel("caseConstantNullAndDefault");
        CoreOp.FuncOp lmodel = lower("caseConstantNullAndDefault");
        String[] args = { "abc", "hello", null };
        for (String arg : args) {
            Assertions.assertEquals(caseConstantNullAndDefault(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(caseConstantNullAndDefault(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    private static String caseConstantNullAndDefault(String s) {
        return switch (s) {
            case "abc" -> "alphabet";
            case null, default -> "null or default";
        };
    }

    @Test
    void testCaseConstantNullLabel() {
        CoreOp.FuncOp model = getCodeModel("caseConstantNullLabel");
        CoreOp.FuncOp lmodel = lower("caseConstantNullLabel");
        String[] args = {null, "non null"};
        for (String arg : args) {
            Assertions.assertEquals(caseConstantNullLabel(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(caseConstantNullLabel(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    private static String caseConstantNullLabel(String s) { // JavaHighInterpreter.executeSwitchOp(JavaHighInterpreter.java:237)
        return switch (s) {
            case null -> "null";
            default -> "non null";
        };
    }

    @Reflect
    static int nullHandling(Integer value) {
        return switch (value) {
            case null -> -1;
            case 1 -> 10;
            default -> 20;
        };
    }

    @Reflect
    static int nullHandling2(Integer value) {
        return switch (value) {
            case 1 -> 10;
            case null -> -1;
            default -> 20;
        };
    }

    @Reflect
    static int nullHandling3(Integer value) {
        return switch (value) {
            case 1 -> 10;
            case null, default -> 20;
        };
    }

    @Reflect
    static int nullHandling4(Integer value) {
        return switch (value) {
            case 1 -> 10;
            default -> 20;
        };
    }

    static Stream<Method> nullHandlingCases() {
        return Arrays.stream(TestSwitchExpressionOp.class.getDeclaredMethods())
                .filter(m -> m.isAnnotationPresent(Reflect.class))
                .filter(m -> m.getName().startsWith("nullHandling"));
    }

    @ParameterizedTest
    @MethodSource("nullHandlingCases")
    void testNullHandling(Method m) {
        CoreOp.FuncOp f = Op.ofMethod(m).get();
        CoreOp.FuncOp lf = f.transform(CodeTransformer.LOWERING_TRANSFORMER)
                .transform(CodeTransformer.DROP_LOCATION_TRANSFORMER);
        System.out.println(lf.toText());
        for (Integer a : new Integer[]{null, 1, 2}) {
            // I saw this way of testing before
            Object expected = null;
            Throwable expectedEx = null;
            try {
                expected = m.invoke(null, a);
            } catch (Exception ex) {
                expectedEx = ex;
                if (ex instanceof InvocationTargetException) {
                    expectedEx = ex.getCause();
                }
            }
            Object actual = null;
            Throwable actualEx = null;
            try {
                actual = Interpreter.invoke(MethodHandles.lookup(), f, Arrays.asList(a));
                // interpretation of low level and high level models must produce the same result
                Assertions.assertEquals(actual, Interpreter.invoke(MethodHandles.lookup(), lf, Arrays.asList(a)));
            } catch (Exception ex) {
                actualEx = ex;
            }
            if (expectedEx != null) {
                Assertions.assertSame(expectedEx.getClass(), actualEx.getClass());
            } else {
                Assertions.assertEquals(expected, actual);
            }
        }
    }

    @Reflect
    static String nonExhaustiveCase1(String s) {
        return switch (s) {
            case "A" -> "Alphabet";
            case "#" -> "Special char";
            default -> "Something else";
        };
    }

    @Reflect
    static String nonExhaustiveCase2(Object o) {
        return switch (o) {
            case Number _ -> "number";
            case Object _ -> "else"; // implicit default
        };
    }

    static Stream<Method> nonExhaustiveSwitchExprCases() {
        return Arrays.stream(TestSwitchExpressionOp.class.getDeclaredMethods())
                .filter(m -> m.getName().startsWith("nonExhaustiveCase"));
    }

    @ParameterizedTest
    @MethodSource("nonExhaustiveSwitchExprCases")
    void testInterpretNonExhaustiveSwitchExpr(Method m) {
        CoreOp.FuncOp fop = Op.ofMethod(m).get();
        CoreOp.FuncOp tfop = fop.transform(REMOVE_DEFAULT_LABEL_FROM_SWITCH_OP);
        Assertions.assertThrows(MatchException.class,
                () -> Interpreter.invoke(MethodHandles.lookup(), tfop, "unhandledValue"));
    }

    static final CodeTransformer REMOVE_DEFAULT_LABEL_FROM_SWITCH_OP = (b, op) -> {
        // removes the default label and its action to make the sw non exhaustive
        // expect the default case to be the last
        if (op instanceof JavaOp.SwitchOp swOp) {
            List<Body.Builder> list = swOp.bodies().subList(0, swOp.bodies().size() - 2).stream()
                    .map(body -> body.transform(b.context(), b.transformer()))
                    .toList();
            JavaOp.SwitchOp newSwOp;
            if (swOp instanceof JavaOp.SwitchExpressionOp) {
                newSwOp = JavaOp.switchExpression(b.context().getValue(swOp.operands().getFirst()), list);
            } else {
                newSwOp = JavaOp.switchStatement(b.context().getValue(swOp.operands().getFirst()), list);
            }
            b.context().mapValue(swOp.result(), b.add(newSwOp));
        } else {
            b.add(op);
        }
        return b;
    };

    @Reflect
    static int swOnPrimitive(int value) {
        // lowered model shouldn't check for null
        // this case also exercise that lower use the incoming block for the default action
        return switch (value) {
            default -> 20;
        };
    }

    @Test
    void testSwOnPrimitive() {
        CoreOp.FuncOp model = getCodeModel("swOnPrimitive");
        CoreOp.FuncOp lmodel = model.transform(CodeTransformer.LOWERING_TRANSFORMER);
        for (int i : new int[]{1, 2}) {
            Assertions.assertEquals(swOnPrimitive(i), Interpreter.invoke(MethodHandles.lookup(), lmodel, i));
        }
    }

    @Test
    void testCaseConstantThrow() {
        CoreOp.FuncOp model = getCodeModel("caseConstantThrow");
        CoreOp.FuncOp lmodel = lower("caseConstantThrow");
        Assertions.assertThrows(IllegalArgumentException.class, () -> Interpreter.invoke(MethodHandles.lookup(), lmodel, 8));
        Assertions.assertThrows(IllegalArgumentException.class, () -> Interpreter.invoke(MethodHandles.lookup(), lmodel, 8));
        int[] args = {9, 10};
        for (int arg : args) {
            Assertions.assertEquals(caseConstantThrow(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(caseConstantThrow(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    private static String caseConstantThrow(Integer i) {
        return switch (i) {
            case 8 -> throw new IllegalArgumentException();
            case 9 -> "NINE";
            default -> "An integer";
        };
    }

    @Test
    void testCaseConstantMultiLabels() {
        CoreOp.FuncOp model = getCodeModel("caseConstantMultiLabels");
        CoreOp.FuncOp lmodel = lower("caseConstantMultiLabels");
        char[] args = {'a', 'e', 'i', 'o', 'u', 'j', 'p', 'g'};
        for (char arg : args) {
            Assertions.assertEquals(caseConstantMultiLabels(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(caseConstantMultiLabels(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    private static String caseConstantMultiLabels(char c) {
        return switch (Character.toLowerCase(c)) {
            case 'a', 'e', 'i', 'o', 'u': yield "vowel";
            default: yield "consonant";
        };
    }

    @Test
    void testCaseConstantBehaviorIsSyntaxIndependent() {
        CoreOp.FuncOp ruleExpression = getCodeModel("caseConstantRuleExpression");
        CoreOp.FuncOp ruleBlock = getCodeModel("caseConstantRuleBlock");
        CoreOp.FuncOp statement = getCodeModel("caseConstantStatement");
        CoreOp.FuncOp lRuleExpression = lower("caseConstantRuleExpression");
        CoreOp.FuncOp lRuleBlock = lower("caseConstantRuleBlock");
        CoreOp.FuncOp lStatement = lower("caseConstantStatement");

        String[] args = {"FOO", "BAR", "BAZ", "OTHER"};

        for (String arg : args) {
            Assertions.assertEquals(Interpreter.invoke(MethodHandles.lookup(), lRuleBlock, arg),
                    Interpreter.invoke(MethodHandles.lookup(), lRuleExpression, arg));
            Assertions.assertEquals(Interpreter.invoke(MethodHandles.lookup(), lStatement, arg),
                    Interpreter.invoke(MethodHandles.lookup(), lRuleExpression, arg));

            Assertions.assertEquals(Interpreter.invoke(MethodHandles.lookup(), ruleBlock, arg),
                    Interpreter.invoke(MethodHandles.lookup(), ruleExpression, arg));
            Assertions.assertEquals(Interpreter.invoke(MethodHandles.lookup(), statement, arg),
                    Interpreter.invoke(MethodHandles.lookup(), ruleExpression, arg));
        }
    }

    @Reflect
    public static String caseConstantRuleExpression(String r) {
        return switch (r) {
            case "FOO" -> "BAR";
            case "BAR" -> "BAZ";
            case "BAZ" -> "FOO";
            default -> "";
        };
    }

    @Reflect
    public static String caseConstantRuleBlock(String r) {
        return switch (r) {
            case "FOO" -> {
                yield "BAR";
            }
            case "BAR" -> {
                yield "BAZ";
            }
            case "BAZ" -> {
                yield "FOO";
            }
            default -> {
                yield "";
            }
        };
    }

    @Reflect
    private static String caseConstantStatement(String s) {
        return switch (s) {
            case "FOO": yield "BAR";
            case "BAR": yield "BAZ";
            case "BAZ": yield "FOO";
            default: yield "";
        };
    }

    @Test
    void testCaseConstantConv() {
        CoreOp.FuncOp model = getCodeModel("caseConstantConv");
        CoreOp.FuncOp lmodel = lower("caseConstantConv");
        short[] args = {1, 2, 3, 4};
        for (short arg : args) {
            Assertions.assertEquals(caseConstantConv(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(caseConstantConv(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    static String caseConstantConv(short a) {
        final short s = 1;
        final byte b = 2;
        return switch (a) {
            case s -> "one"; // identity
            case b -> "three"; // widening primitive conversion
            case 3 -> "two"; // narrowing primitive conversion
            default -> "default";
        };
    }

    @Test
    void testCaseConstantConv2() {
        CoreOp.FuncOp model = getCodeModel("caseConstantConv2");
        CoreOp.FuncOp lmodel = lower("caseConstantConv2");
        Byte[] args = {1, 2, 3};
        for (Byte arg : args) {
            Assertions.assertEquals(caseConstantConv2(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(caseConstantConv2(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    static String caseConstantConv2(Byte a) {
        final byte b = 2;
        return switch (a) {
            case 1 -> "one"; // narrowing primitive conversion followed by a boxing conversion
            case b -> "two"; // boxing
            default -> "default";
        };
    }

    @Test
    void testUnconditionalPattern() {
        CoreOp.FuncOp model = getCodeModel("unconditionalPattern");
        CoreOp.FuncOp lmodel = lower("unconditionalPattern");
        String[] args = {"A", "X"};
        for (String arg : args) {
            Assertions.assertEquals(unconditionalPattern(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(unconditionalPattern(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    static String unconditionalPattern(String s) {
        return switch (s) {
            case "A" -> "A";
            case Object o -> "default";
        };
    }

    @Test
    void testUnconditionalPatternWithUsedBinding() {
        CoreOp.FuncOp model = getCodeModel("unconditionalPatternWithUsedBinding");
        CoreOp.FuncOp lmodel = lower("unconditionalPatternWithUsedBinding");
        String[] args = {"A", "X"};
        for (String arg : args) {
            Assertions.assertEquals(unconditionalPatternWithUsedBinding(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(unconditionalPatternWithUsedBinding(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    static String unconditionalPatternWithUsedBinding(String s) {
        return switch (s) {
            case "A" -> "A";
            case Object o -> o.toString();
        };
    }

    @Test
    void testOnlyDefault() {
        CoreOp.FuncOp model = lower("onlyDefault");
        CoreOp.FuncOp lmodel = lower("onlyDefault");
        String[] args = {"A", "X"};
        for (String arg : args) {
            Assertions.assertEquals(onlyDefault(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(onlyDefault(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    static String onlyDefault(String s) {
        return switch (s) {
            default -> "A";
        };
    }

    @Test
    void testDefaultCaseNotTheLast() {
        CoreOp.FuncOp model = getCodeModel("defaultCaseNotTheLast");
        CoreOp.FuncOp lmodel = lower("defaultCaseNotTheLast");
        String[] args = {"something", "M", "A"};
        for (String arg : args) {
            Assertions.assertEquals(defaultCaseNotTheLast(arg), Interpreter.invoke(MethodHandles.lookup(), lmodel, arg));
            Assertions.assertEquals(defaultCaseNotTheLast(arg), Interpreter.invoke(MethodHandles.lookup(), model, arg));
        }
    }

    @Reflect
    static String defaultCaseNotTheLast(String s) {
        return switch (s) {
            default -> "else";
            case "M" -> "Mow";
            case "A" -> "Aow";
        };
    }

    @Reflect
    static String caseConstantPrimitiveWrapperSelector(Integer i) {
        return switch (i) {
            case 1 -> "one";
            case 2, 3 -> "two or three";
            default -> "else";
        };
    }

    @Test
    void testCaseConstantPrimitiveWrapperSelector() {
        CoreOp.FuncOp f = getCodeModel("caseConstantPrimitiveWrapperSelector");
        CoreOp.FuncOp lf = lower("caseConstantPrimitiveWrapperSelector");
        Integer[] args = {1, 2, 3, 4};
        for (Integer a : args) {
            Assertions.assertEquals(caseConstantPrimitiveWrapperSelector(a),
                    Interpreter.invoke(MethodHandles.lookup(), lf, a));
            Assertions.assertEquals(caseConstantPrimitiveWrapperSelector(a),
                    Interpreter.invoke(MethodHandles.lookup(), f, a));
        }
    }

    @Reflect
    static String constantLabelCasted(int i) {
        return switch (i) {
            case (byte) 1 -> "one";
            default -> "not one";
        };
    }

    @Test
    void testConstantLabelCasted() {
        CoreOp.FuncOp f = getCodeModel("constantLabelCasted");
        CoreOp.FuncOp lf = lower("constantLabelCasted");
        int[] args = {-1, 1};
        for (int a : args) {
            Assertions.assertEquals(constantLabelCasted(a), Interpreter.invoke(MethodHandles.lookup(), lf, a));
            Assertions.assertEquals(constantLabelCasted(a), Interpreter.invoke(MethodHandles.lookup(), f, a));
        }
    }

    @Reflect
    static String caseConstantStringLiteral(String s) {
        return switch (s) {
            case "1" -> "one";
            case "2", "3" -> "two or three";
            default -> "else";
        };
    }

    @Test
    void testCeaseConstantStringLiteral() {
        CoreOp.FuncOp f = getCodeModel("caseConstantStringLiteral");
        CoreOp.FuncOp lf = lower("caseConstantStringLiteral");
        String[] args = {"1", "2", "3", ""};
        for (String a : args) {
            Assertions.assertEquals(caseConstantStringLiteral(a), Interpreter.invoke(MethodHandles.lookup(), lf, a));
            Assertions.assertEquals(caseConstantStringLiteral(a), Interpreter.invoke(MethodHandles.lookup(), f, a));
        }
    }

    @Reflect
    static String casePatternWithCaseConstant2(Integer i) {
        return switch (i) {
            case 0 -> "zero";
            case Integer j when j > 0 -> "positive";
            case Integer _ -> "negative";
        };
    }

    @Test
    void testCasePatterWithCaseConstant() {
        CoreOp.FuncOp f = getCodeModel("casePatternWithCaseConstant2");
        CoreOp.FuncOp lf = lower("casePatternWithCaseConstant2");
        Integer[] args = {2, 0, -1};
        for (Integer a : args) {
            Assertions.assertEquals(casePatternWithCaseConstant2(a), Interpreter.invoke(MethodHandles.lookup(), lf, a));
            Assertions.assertEquals(casePatternWithCaseConstant2(a), Interpreter.invoke(MethodHandles.lookup(), f, a));
        }
    }

    @Test
    void testBuildingSwOpWithMoreThanOneDefaultCase() {
        String model = """
                func @"f" (%0 : java.type:"java.lang.String")java.type:"java.lang.String" -> {
                    %1 : Var<java.type:"java.lang.String"> = var %0 @"s";
                    %2 : java.type:"java.lang.String" = var.load %1;
                    %3 : java.type:"java.lang.String" = java.switch.expression %2
                        ()java.type:"boolean" -> {
                            %4 : java.type:"boolean" = constant @true;
                            yield %4;
                        }
                        ()java.type:"java.lang.String" -> {
                            %5 : java.type:"java.lang.String" = constant @"else";
                            yield %5;
                        }
                        ()java.type:"boolean" -> {
                            %6 : java.type:"boolean" = constant @true;
                            yield %6;
                        }
                        ()java.type:"java.lang.String" -> {
                            %7 : java.type:"java.lang.String" = constant @"else";
                            yield %7;
                        };
                    return %3;
                };
                """;
        var exception = Assertions.assertThrows(IllegalStateException.class, () -> OpParser.fromText(JavaOp.JAVA_DIALECT_FACTORY, model));
        Assertions.assertTrue(exception.getMessage().contains("can't have more than one DEFAULT case"));
    }

    @Test
    void testBuildingSwOpWithMoreThanOneNullCase() {
        String model = """
                func @"f" (%0 : java.type:"java.lang.Integer")java.type:"int" -> {
                  %1 : Var<java.type:"java.lang.Integer"> = var %0 @"value";
                  %2 : java.type:"java.lang.Integer" = var.load %1;
                  %3 : java.type:"int" = java.switch.expression %2
                      (%4 : java.type:"java.lang.Integer")java.type:"boolean" -> {
                          %5 : java.type:"java.lang.Integer" = constant @null;
                          %6 : java.type:"boolean" = eq %4 %5;
                          yield %6;
                      }
                      ()java.type:"int" -> {
                          %7 : java.type:"int" = constant @-1;
                          yield %7;
                      }
                      (%15 : java.type:"java.lang.Integer")java.type:"boolean" -> {
                          %16 : java.type:"java.lang.Integer" = constant @null;
                          %17 : java.type:"boolean" = eq %15 %16;
                          yield %17;
                      }
                      ()java.type:"int" -> {
                          %7 : java.type:"int" = constant @-1;
                          yield %7;
                      }
                      ()java.type:"boolean" -> {
                          %13 : java.type:"boolean" = constant @true;
                          yield %13;
                      }
                      ()java.type:"int" -> {
                          %14 : java.type:"int" = constant @20;
                          yield %14;
                      };
                  return %3;
              };
                """;
        var exception = Assertions.assertThrows(IllegalStateException.class, () -> OpParser.fromText(JavaOp.JAVA_DIALECT_FACTORY, model));
        Assertions.assertTrue(exception.getMessage().contains("can't have more than one NULL case"));
    }

    // we are not testing switch expr that has no default,
    // because to test for MatchException we need to set up separate compilation
    // in compiler tests we are checking that the code model contains a default case that throws MatchException
    // that should be enough

    private static CoreOp.FuncOp lower(String methodName) {
        return lower(getCodeModel(methodName));
    }

    private static CoreOp.FuncOp lower(CoreOp.FuncOp f) {
        CoreOp.FuncOp lf = f.transform(CodeTransformer.LOWERING_TRANSFORMER);
        return lf;
    }

    private static void writeModel(CoreOp.FuncOp f, OutputStream os, OpWriter.Option... options) {
        StringWriter sw = new StringWriter();
        new OpWriter(sw, options).writeOp(f);
        try {
            os.write(sw.toString().getBytes());
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }

    private static CoreOp.FuncOp getCodeModel(String methodName) {
        Optional<Method> om = Stream.of(TestSwitchExpressionOp.class.getDeclaredMethods())
                .filter(m -> m.getName().equals(methodName))
                .findFirst();

        return Op.ofMethod(om.get()).get();
    }
}

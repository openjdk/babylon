/*
 * Copyright (c) 2024, 2026, Oracle and/or its affiliates. All rights reserved.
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

package hat.phases;

import jdk.incubator.code.Op;
import jdk.incubator.code.dialect.core.FunctionType;
import jdk.incubator.code.dialect.java.JavaOp;
import jdk.incubator.code.dialect.java.MethodRef;
import jdk.incubator.code.extern.ExternalizedOp;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.util.Arrays;
import java.util.List;

final class BinaryOps {
    // int

    public static int add(int l, int r) {
        return l + r;
    }

    public static int sub(int l, int r) {
        return l - r;
    }

    public static int mul(int l, int r) {
        return l * r;
    }

    public static int div(int l, int r) {
        return l / r;
    }

    public static int mod(int l, int r) {
        return l % r;
    }

    public static int or(int l, int r) {
        return l | r;
    }

    public static int and(int l, int r) {
        return l & r;
    }

    public static int xor(int l, int r) {
        return l ^ r;
    }

    public static int lshl(int l, int r) {
        return l << r;
    }

    public static int ashr(int l, int r) {
        return l >> r;
    }

    public static int lshr(int l, int r) {
        return l >>> r;
    }

    public static int lshl(int l, long r) {
        return l << r;
    }

    public static int ashr(int l, long r) {
        return l >> r;
    }

    public static int lshr(int l, long r) {
        return l >>> r;
    }

    public static boolean eq(int l, int r) {
        return l == r;
    }

    public static boolean neq(int l, int r) {
        return l != r;
    }

    public static boolean gt(int l, int r) {
        return l > r;
    }

    public static boolean ge(int l, int r) {
        return l >= r;
    }

    public static boolean lt(int l, int r) {
        return l < r;
    }

    public static boolean le(int l, int r) {
        return l <= r;
    }

    // resolution
    private static MethodType resolveToMethodType(FunctionType ft) {
        try {
            return MethodRef.toNominalDescriptor(ft).resolveConstantDesc(MethodHandles.publicLookup());
        } catch (ReflectiveOperationException e) {
            return null;
        }
    }

    // @@@ we might revisit the mechanism to resolve a method and cache the result - JDK-8378294
    private static MethodHandle opHandle(String methodName, FunctionType ft) {
        MethodType mt = resolveToMethodType(ft);
        if (mt == null) return null;
        mt = mt.erase();
        try {
            return MethodHandles.lookup().findStatic(BinaryOps.class, methodName, mt);
        } catch (NoSuchMethodException e) {
            return null;
        } catch (IllegalAccessException e) {
            throw new InternalError("Should not reach here");
        }
    }

    static Object evaluate(Op op, List<Object> operands) {
        String mn = (op instanceof ExternalizedOp.Externalizable eop)
                ? eop.externalizeOpName()
                : op.getClass().getName();
        MethodHandle mh = opHandle(mn, op.opSignature());
        if (mh == null) {
            throw new UnsupportedOperationException("Unsupported evaluation for operation " + op);
        }
        try {
            return mh.invokeWithArguments(operands);
        } catch (ArithmeticException e) {
            throw e;
        } catch (Throwable e) {
            throw new InternalError("Should not reach here", e);
        }
    }

    static Object evaluate(Op op, Object... operands) {
        return evaluate(op, Arrays.asList(operands));
    }
}

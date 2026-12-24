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
package hat.dialect;

import hat.codetypes.TileType;
import jdk.incubator.code.AbstractOp;
import jdk.incubator.code.CodeContext;
import jdk.incubator.code.CodeTransformer;
import jdk.incubator.code.CodeType;
import jdk.incubator.code.Op;
import jdk.incubator.code.Value;
import jdk.incubator.code.dialect.java.JavaType;
import jdk.incubator.code.extern.ExternalizedOp;
import optkl.util.ops.Precedence;

import java.util.List;
import java.util.Map;

// Arithmetic Math Ops extended from Triton PoC and adapted to the Tile Programming Model
public class ArithMathOps {

    public abstract static class ArithMathOp extends AbstractOp implements ExternalizedOp.Externalizable {
        final String opName;
        final CodeType resultType;

        protected ArithMathOp(ExternalizedOp def) {
            super(def.operands());

            this.opName = def.name();
            this.resultType = def.resultType();
        }

        ArithMathOp(ArithMathOp that, CodeContext cc) {
            super(that, cc);

            this.opName = that.opName;
            this.resultType = that.resultType;
        }

        ArithMathOp(String name, CodeType resultType, List<? extends Value> operands) {
            super(operands);

            this.opName = name;
            this.resultType = resultType;
        }

        @Override
        public CodeType resultType() {
            return resultType;
        }

        @Override
        public String externalizeOpName() {
            return opName;
        }

    }

    public static class ConstantOp extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.constant";
        public static final String ATTRIBUTE_CONSTANT_VALUE = "value";

        final Object value;

        public static ConstantOp create(ExternalizedOp def) {
            if (!def.operands().isEmpty()) {
                throw new IllegalArgumentException("Operation must have zero operands");
            }
            Object value = processConstantValue(def.resultType(), getDefaultAttributeValue(def, ATTRIBUTE_CONSTANT_VALUE));
            return new ConstantOp(def, value);
        }

        static Object processConstantValue(CodeType codeType, Object value) {
            if (codeType.equals(JavaType.BOOLEAN) && value instanceof Boolean) {
                return value;
            } else if (codeType.equals(JavaType.BYTE) && value instanceof Number n) {
                return n.byteValue();
            } else if (codeType.equals(JavaType.SHORT) && value instanceof Number n) {
                return n.shortValue();
            } else if (codeType.equals(JavaType.CHAR) && value instanceof Character) {
                return value;
            } else if (codeType.equals(JavaType.INT) && value instanceof Number n) {
                return n.intValue();
            } else if (codeType.equals(JavaType.LONG) && value instanceof Number n) {
                return n.longValue();
            } else if (codeType.equals(JavaType.FLOAT) && value instanceof Number n) {
                return n.floatValue();
            } else if (codeType.equals(JavaType.DOUBLE) && value instanceof Number n) {
                return n.doubleValue();
            } else if (codeType instanceof TileType tt) {
                return processConstantValue(tt.dType(), value);
            }
            throw new UnsupportedOperationException("Unsupported constant type and value: " + codeType + " " + value);
        }

        ConstantOp(ExternalizedOp def, Object value) {
            super(def);

            this.value = value;
        }

        ConstantOp(ConstantOp that, CodeContext cc) {
            super(that, cc);

            this.value = that.value;
        }

        @Override
        public ConstantOp transform(CodeContext cc, CodeTransformer ot) {
            return new ConstantOp(this, cc);
        }

        ConstantOp(CodeType type, Object value) {
            super(NAME, type, List.of());

            this.value = value;
        }

        @Override
        public Map<String, Object> externalize() {
            return Map.of(ATTRIBUTE_CONSTANT_VALUE, value);
        }

        public Object value() {
            return value;
        }
    }

    public static class AddOp extends ArithMathOp implements Precedence.Additive {
        public static final String NAME = "arith.add";

        public AddOp(ExternalizedOp def) {
            super(def);
        }

        AddOp(AddOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public AddOp transform(CodeContext cc, CodeTransformer ot) {
            return new AddOp(this, cc);
        }

        AddOp(CodeType type, Value a, Value b) {
            super(NAME, type, List.of(a, b));
        }

        AddOp(CodeType type, Value a, Value b, Value roundingMode) {
            super(NAME, type, List.of(a, b, roundingMode));
        }

        public boolean hasRoundingModeDefined() {
            return operands().size() > 2;
        }
    }

    public static class LessThanOp extends ArithMathOp implements Precedence.Relational {
        public static final String NAME = "arith.lessThan";

        public LessThanOp(ExternalizedOp def) {
            super(def);
        }

        LessThanOp(LessThanOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public LessThanOp transform(CodeContext cc, CodeTransformer ot) {
            return new LessThanOp(this, cc);
        }

        LessThanOp(CodeType type, Value a, Value b) {
            super(NAME, type, List.of(a, b));
        }
    }

    public static class GreaterThanOp extends ArithMathOp implements Precedence.Relational {
        public static final String NAME = "arith.greaterThan";

        public GreaterThanOp(ExternalizedOp def) {
            super(def);
        }

        GreaterThanOp(GreaterThanOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public GreaterThanOp transform(CodeContext cc, CodeTransformer ot) {
            return new GreaterThanOp(this, cc);
        }

        GreaterThanOp(CodeType type, Value a, Value b) {
            super(NAME, type, List.of(a, b));
        }

    }

    public static class AndOp extends ArithMathOp implements Precedence.And {
        public static final String NAME = "arith.and";

        public AndOp(ExternalizedOp def) {
            super(def);
        }

        AndOp(AndOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public AndOp transform(CodeContext cc, CodeTransformer ot) {
            return new AndOp(this, cc);
        }

        AndOp(CodeType type, Value a, Value b) {
            super(NAME, type, List.of(a, b));
        }
    }

    public static class OrOp extends ArithMathOp implements Precedence.Or {
        public static final String NAME = "arith.or";

        public OrOp(ExternalizedOp def) {
            super(def);
        }

        OrOp(OrOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public OrOp transform(CodeContext cc, CodeTransformer ot) {
            return new OrOp(this, cc);
        }

        OrOp(CodeType type, Value a, Value b) {
            super(NAME, type, List.of(a, b));
        }

    }

    public static class TransposeOp extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.transpose";

        public TransposeOp(ExternalizedOp def) {
            super(def);
        }

        TransposeOp(TransposeOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public TransposeOp transform(CodeContext cc, CodeTransformer ot) {
            return new TransposeOp(this, cc);
        }

        TransposeOp(CodeType type, Value a) {
            super(NAME, type, List.of(a));
        }

    }

    public static class ReshapeOp extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.reshape";

        public ReshapeOp(ExternalizedOp def) {
            super(def);
        }

        ReshapeOp(ReshapeOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public ReshapeOp transform(CodeContext cc, CodeTransformer ot) {
            return new ReshapeOp(this, cc);
        }

        ReshapeOp(CodeType type, Value tensor, Value shape) {
            super(NAME, type, List.of(tensor, shape));
        }

    }

    public static class PermuteOp extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.permute";

        public PermuteOp(ExternalizedOp def) {
            super(def);
        }

        PermuteOp(PermuteOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public PermuteOp transform(CodeContext cc, CodeTransformer ot) {
            return new PermuteOp(this, cc);
        }

        PermuteOp(CodeType type, Value tensor, Value shape) {
            super(NAME, type, List.of(tensor, shape));
        }

    }

    public static class MMAOp extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.mma";

        public MMAOp(ExternalizedOp def) {
            super(def);
        }

        MMAOp(MMAOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public MMAOp transform(CodeContext cc, CodeTransformer ot) {
            return new MMAOp(this, cc);
        }

        MMAOp(Value tensorA, Value tensorB, Value tensorC) {
            super(NAME, tensorC.type(), List.of(tensorA, tensorB, tensorC));
        }

    }

    public static class SubOp extends ArithMathOp implements Precedence.Additive {
        public static final String NAME = "arith.sub";

        public SubOp(ExternalizedOp def) {
            super(def);
        }

        SubOp(SubOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public SubOp transform(CodeContext cc, CodeTransformer ot) {
            return new SubOp(this, cc);
        }

        SubOp(CodeType type, Value a, Value b) {
            super(NAME, type, List.of(a, b));
        }

        SubOp(CodeType type, Value a, Value b, Value roundingMode) {
            super(NAME, type, List.of(a, b, roundingMode));
        }

        public boolean hasRoundingModeDefined() {
            return operands().size() > 2;
        }
    }

    public static class MulOp extends ArithMathOp implements Precedence.Multiplicative {
        public static final String NAME = "arith.mul";

        public MulOp(ExternalizedOp def) {
            super(def);
        }

        MulOp(MulOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public MulOp transform(CodeContext cc, CodeTransformer ot) {
            return new MulOp(this, cc);
        }

        MulOp(CodeType type, Value a, Value b) {
            super(NAME, type, List.of(a, b));
        }

        MulOp(CodeType type, Value a, Value b, Value roundingMode) {
            super(NAME, type, List.of(a, b, roundingMode));
        }

        public boolean hasRoundingModeDefined() {
            return operands().size() > 2;
        }
    }

    public static class CDivOp extends ArithMathOp implements Precedence.Multiplicative {
        public static final String NAME = "arith.cdiv";

        public CDivOp(ExternalizedOp def) {
            super(def);
        }

        CDivOp(CDivOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public CDivOp transform(CodeContext cc, CodeTransformer ot) {
            return new CDivOp(this, cc);
        }

        CDivOp(CodeType type, Value a, Value b) {
            super(NAME, type, List.of(a, b));
        }
    }

    public static class MaxOp extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.max";

        public MaxOp(ExternalizedOp def) {
            super(def);
        }

        MaxOp(MaxOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public MaxOp transform(CodeContext cc, CodeTransformer ot) {
            return new MaxOp(this, cc);
        }

        MaxOp(CodeType type, Value tensor, Value index) {
            super(NAME, type, List.of(tensor, index));
        }

        MaxOp(CodeType type, Value tensor) {
            super(NAME, type, List.of(tensor));
        }

        MaxOp(CodeType type, Value tensor, Value index, Value keepDim) {
            super(NAME, type, List.of(tensor, index, keepDim));
        }
    }

    public static class MinOp extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.min";

        public MinOp(ExternalizedOp def) {
            super(def);
        }

        MinOp(MinOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public MinOp transform(CodeContext cc, CodeTransformer ot) {
            return new MinOp(this, cc);
        }

        MinOp(CodeType type, Value tensor, Value index) {
            super(NAME, type, List.of(tensor, index));
        }

        MinOp(CodeType type, Value tensor) {
            super(NAME, type, List.of(tensor));
        }

        MinOp(CodeType type, Value tensor, Value index, Value keepDim) {
            super(NAME, type, List.of(tensor, index, keepDim));
        }
    }

    public static class TrueDivOp extends ArithMathOp implements Precedence.Multiplicative {
        public static final String NAME = "arith.truediv";

        public TrueDivOp(ExternalizedOp def) {
            super(def);
        }

        TrueDivOp(TrueDivOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public TrueDivOp transform(CodeContext cc, CodeTransformer ot) {
            return new TrueDivOp(this, cc);
        }

        TrueDivOp(CodeType type, Value a, Value b) {
            super(NAME, type, List.of(a, b));
        }

        TrueDivOp(CodeType type, Value a, Value b, Value rounding) {
            super(NAME, type, List.of(a, b, rounding));
        }

        public boolean hasRoundingModeDefined() {
            return operands().size() > 2;
        }
    }

    public static class MaximumOp extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.maximum";

        public MaximumOp(ExternalizedOp def) {
            super(def);
        }

        MaximumOp(MaximumOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public MaximumOp transform(CodeContext cc, CodeTransformer ot) {
            return new MaximumOp(this, cc);
        }

        MaximumOp(CodeType type, Value tileA, Value tileB) {
            super(NAME, type, List.of(tileA, tileB));
        }

    }

    public static class MinimumOp extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.mininum";

        public MinimumOp(ExternalizedOp def) {
            super(def);
        }

        MinimumOp(MinimumOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public MinimumOp transform(CodeContext cc, CodeTransformer ot) {
            return new MinimumOp(this, cc);
        }

        MinimumOp(CodeType type, Value a, Value b) {
            super(NAME, type, List.of(a, b));
        }
    }

    public static class ExpOp extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.exp";

        public ExpOp(ExternalizedOp def) {
            super(def);
        }

        ExpOp(ExpOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public ExpOp transform(CodeContext cc, CodeTransformer ot) {
            return new ExpOp(this, cc);
        }

        ExpOp(CodeType type, Value tileA) {
            super(NAME, type, List.of(tileA));
        }

        ExpOp(CodeType type, Value tileA, Value rounding) {
            super(NAME, type, List.of(tileA, rounding));
        }

        public boolean hasRoundingMode() {
            return operands().size() > 1;
        }
    }

    public static class Exp2Op extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.exp2";

        public Exp2Op(ExternalizedOp def) {
            super(def);
        }

        Exp2Op(Exp2Op that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public Exp2Op transform(CodeContext cc, CodeTransformer ot) {
            return new Exp2Op(this, cc);
        }

        Exp2Op(CodeType type, Value tileA) {
            super(NAME, type, List.of(tileA));
        }
    }

    public static class SqrtOp extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.sqrt";

        public SqrtOp(ExternalizedOp def) {
            super(def);
        }

        SqrtOp(SqrtOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public SqrtOp transform(CodeContext cc, CodeTransformer ot) {
            return new SqrtOp(this, cc);
        }

        SqrtOp(CodeType type, Value tileA) {
            super(NAME, type, List.of(tileA));
        }

        SqrtOp(CodeType type, Value tileA, Value rounding) {
            super(NAME, type, List.of(tileA, rounding));
        }

        public boolean hasRoundingMode() {
            return operands().size() > 1;
        }
    }

    public static class RsqrtOp extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.rsqrt";

        public RsqrtOp(ExternalizedOp def) {
            super(def);
        }

        RsqrtOp(RsqrtOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public RsqrtOp transform(CodeContext cc, CodeTransformer ot) {
            return new RsqrtOp(this, cc);
        }

        RsqrtOp(CodeType type, Value tileA) {
            super(NAME, type, List.of(tileA));
        }
    }

    public static class LogOp extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.log";

        public LogOp(ExternalizedOp def) {
            super(def);
        }

        LogOp(LogOp that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public LogOp transform(CodeContext cc, CodeTransformer ot) {
            return new LogOp(this, cc);
        }

        LogOp(CodeType type, Value tileA) {
            super(NAME, type, List.of(tileA));
        }
    }

    public static class Log2Op extends ArithMathOp implements Precedence.Invoke {
        public static final String NAME = "arith.log2";

        public Log2Op(ExternalizedOp def) {
            super(def);
        }

        Log2Op(Log2Op that, CodeContext cc) {
            super(that, cc);
        }

        @Override
        public Log2Op transform(CodeContext cc, CodeTransformer ot) {
            return new Log2Op(this, cc);
        }

        Log2Op(CodeType type, Value tileA) {
            super(NAME, type, List.of(tileA));
        }
    }

    static Object getDefaultAttributeValue(ExternalizedOp def, String attributeName) {
        return TileOps.getDefaultAttributeValue(def, attributeName);
    }

    // Tile Arith factory

    public static ConstantOp constant(CodeType type, Object value) {
        return new ConstantOp(type, value);
    }

    public static MulOp mul(CodeType type, Value a, Value b) {
        return new MulOp(type, a, b);
    }

    public static MulOp mul(CodeType type, Value a, Value b, Value rounding) {
        return new MulOp(type, a, b, rounding);
    }

    public static AddOp add(CodeType type, Value a, Value b) {
        return new AddOp(type, a, b);
    }

    public static AddOp add(CodeType type, Value a, Value b, Value rounding) {
        return new AddOp(type, a, b, rounding);
    }

    public static SubOp sub(CodeType type, Value a, Value b) {
        return new SubOp(type, a, b);
    }

    public static SubOp sub(CodeType type, Value a, Value b, Value rounding) {
        return new SubOp(type, a, b, rounding);
    }

    public static CDivOp cdiv(CodeType type, Value a, Value b) {
        return new CDivOp(type, a, b);
    }

    public static MinimumOp minimum(CodeType type, Value a, Value b) {
        return new MinimumOp(type, a, b);
    }

    public static MaxOp max(CodeType type, Value tensor, Value index, Value keepDim) {
        return new MaxOp(type, tensor, index, keepDim);
    }

    public static MaxOp max(CodeType type, Value tensor) {
        return new MaxOp(type, tensor);
    }

    public static MinOp min(CodeType type, Value tensor) {
        return new MinOp(type, tensor);
    }

    public static Op min(CodeType type,  Value tensor, Value axes, Value keepDims) {
        return new MinOp(type,tensor, axes, keepDims);
    }

    public static TrueDivOp truediv(CodeType type, Value a, Value b) {
        return new TrueDivOp(type, a, b);
    }

    public static TrueDivOp truediv(CodeType type, Value a, Value b, Value rounding) {
        return new TrueDivOp(type, a, b, rounding);
    }

    public static TransposeOp transpose(CodeType type, Value a) {
        return new TransposeOp(type, a);
    }

    public static ReshapeOp reshape(CodeType type, Value tensor, Value shape) {
        return new ReshapeOp(type, tensor, shape);
    }

    public static PermuteOp permute(CodeType type, Value tensor, Value shape) {
        return new PermuteOp(type, tensor, shape);
    }

    public static MMAOp mma(Value tensorA, Value tensorB, Value tensorC) {
        return new MMAOp(tensorA, tensorB, tensorC);
    }

    public static LessThanOp lessThan(CodeType typeResult, Value aValue, Value bValue) {
        return new LessThanOp(typeResult, aValue, bValue);
    }

    public static GreaterThanOp greaterThan(CodeType typeResult, Value aValue, Value bValue) {
        return new GreaterThanOp(typeResult, aValue, bValue);
    }

    public static AndOp and(CodeType typeResult, Value aValue, Value bValue) {
        return new AndOp(typeResult, aValue, bValue);
    }

    public static OrOp or(CodeType typeResult, Value aValue, Value bValue) {
        return new OrOp(typeResult, aValue, bValue);
    }

    public static MaximumOp maximum(CodeType type, Value tileA, Value tileB) {
        return new MaximumOp(type, tileA, tileB);
    }

    public static ExpOp exp(CodeType type, Value tile) {
        return new ExpOp(type, tile);
    }

    public static ExpOp exp(CodeType type, Value tile, Value rounding) {
        return new ExpOp(type, tile, rounding);
    }

    public static Exp2Op exp2(CodeType type, Value tile) {
        return new Exp2Op(type, tile);
    }

    public static SqrtOp sqrt(CodeType type, Value tile) {
        return new SqrtOp(type, tile);
    }

    public static SqrtOp sqrt(CodeType type, Value tile, Value rounding) {
        return new SqrtOp(type, tile, rounding);
    }

    public static RsqrtOp rsqrt(CodeType type, Value tile) {
        return new RsqrtOp(type, tile);
    }

    public static LogOp log(CodeType type, Value tile) {
        return new LogOp(type, tile);
    }

    public static Log2Op log2(CodeType type, Value tile) {
        return new Log2Op(type, tile);
    }

    private ArithMathOps() {
        /* This utility class should not be instantiated */
    }
}
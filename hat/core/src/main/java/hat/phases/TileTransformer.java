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
package hat.phases;

import hat.DType;
import hat.RoundingMode;
import hat.TileContext;
import hat.codetypes.AxesType;
import hat.codetypes.ConstantType;
import hat.codetypes.DimType;
import hat.codetypes.IndexType;
import hat.codetypes.IndicesType;
import hat.codetypes.PtrType;
import hat.codetypes.ShapeType;
import hat.codetypes.TileType;
import hat.dialect.ArithMathOps;
import hat.dialect.DialectFunction;
import hat.dialect.DialectModule;
import hat.dialect.TileForLoopInfo;
import hat.dialect.TileOps;
import hat.types.Tile;
import jdk.incubator.code.Block;
import jdk.incubator.code.Body;
import jdk.incubator.code.CodeContext;
import jdk.incubator.code.CodeTransformer;
import jdk.incubator.code.CodeType;
import jdk.incubator.code.Op;
import jdk.incubator.code.Value;
import jdk.incubator.code.dialect.core.CoreOp;
import jdk.incubator.code.dialect.core.CoreType;
import jdk.incubator.code.dialect.core.SSA;
import jdk.incubator.code.dialect.core.VarType;
import jdk.incubator.code.dialect.java.ClassType;
import jdk.incubator.code.dialect.java.JavaOp;
import jdk.incubator.code.dialect.java.JavaType;
import jdk.incubator.code.dialect.java.MethodRef;
import jdk.incubator.code.dialect.java.PrimitiveType;
import jdk.incubator.code.extern.ExternalizedOp;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.lang.reflect.Type;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import java.util.stream.Stream;

/**
 * Class to perform:
 * a) Type Checks and shape propagation for Tile operations.
 * b) Build custom code model (with dialect) that supports a Tile Programming Model.
 */
public class TileTransformer {

    private static final boolean LOWER_TO_SSA = Boolean.parseBoolean(System.getProperty("LOWER_TO_SSA", "FALSE"));
    private static final boolean SIMPLE_SIGNATURE = Boolean.parseBoolean(System.getProperty("SIMPLE_SIGNATURE", "TRUE"));

    /**
     * Method to perform checks on the shapes and build the corresponding tiles with the correct dimensions and shapes across
     * all operations.
     *
     * @param kernel   Input Kernel
     * @param rType    Return Type
     * @param argTypes Arguments to the Tile Kernel
     * @param <O>      Op type
     */
    public static <O extends Op & Op.Invokable> DialectModule tileFunction(O kernel, CodeType rType, List<? extends CodeType> argTypes, MethodHandles.Lookup lookup) {
        Map<String, List<DialectFunction>> symbolTable = new LinkedHashMap<>();
        List<DialectFunction> tileFunctions = tileFunction(kernel, rType, argTypes, symbolTable, lookup);
        return new DialectModule(tileFunctions.getLast(), tileFunctions.subList(0, tileFunctions.size() - 1));
    }

    /**
     * Process the code tree to find constants that are introduced via the scope of the function being analyzed.
     *
     * @param funcOp Input function
     * @param lookup Method lookup
     * @return A new function with the replacement of FieldLoads/constant with its constant value.
     */
    public static CoreOp.FuncOp processConstantFields(CoreOp.FuncOp funcOp, MethodHandles.Lookup lookup) {
        // Preprocessing constants
        funcOp = funcOp.transform((blockBuilder, op) -> {
            if (op instanceof JavaOp.FieldAccessOp.FieldLoadOp fieldLoadOp && fieldLoadOp.operands().isEmpty()) {
                if (fieldLoadOp.resultType() instanceof PrimitiveType primitiveType && primitiveType.equals(PrimitiveType.INT)) {
                    // Found the int field. we can replace it with a constant value
                    try {
                        VarHandle field = lookup.findStaticVarHandle(lookup.lookupClass(), fieldLoadOp.fieldReference().name(), int.class);
                        // We can pass null because, at this point, we know it is a static field
                        int intValue = (int) field.get();
                        CoreOp.ConstantOp constantOp = CoreOp.constant(primitiveType, intValue);
                        Op.Result constantValue = blockBuilder.add(constantOp);
                        constantOp.setLocation(fieldLoadOp.location());
                        blockBuilder.context().mapValue(fieldLoadOp.result(), constantValue);
                    } catch (ReflectiveOperationException e) {
                        throw new RuntimeException(e);
                    }
                } else {
                    blockBuilder.add(fieldLoadOp);
                }
            } else {
                blockBuilder.add(op);
            }
            return blockBuilder;
        });
        return funcOp;
    }

    /**
     * Process the tile function. It first checks all shapes and builds the code model with custom ops for supporting the Tile Programming Model.
     *
     * @param kernel      Input Kernel
     * @param rType       Return type
     * @param argTypes    Arguments to the Tile Kernel
     * @param symbolTable Symbol Table
     * @param <O>
     * @return A new function which includes the code tree in the Tile format (dialect)
     */
    private static <O extends Op & Op.Invokable> List<DialectFunction> tileFunction(O kernel, CodeType rType, List<? extends CodeType> argTypes,
                                                                                    Map<String, List<DialectFunction>> symbolTable,
                                                                                    MethodHandles.Lookup lookup) {

        String signature = (kernel instanceof CoreOp.FuncOp f) ? f.funcName() : "kernel";
        if (!SIMPLE_SIGNATURE) {
            signature = signature(signature, rType, argTypes);
        }

        if (symbolTable.containsKey(signature)) {
            return symbolTable.get(signature);
        }

        Map<Value, CodeType> valueTypeMap = new HashMap<>();

        Deque<O> stack = new ArrayDeque<>();
        stack.push(kernel);

        Map<O, FunctionTable> functionTable = new HashMap<>();
        functionTable.put(kernel, new FunctionTable(rType, argTypes));

        Map<O, MethodRef> methodRefMap = new HashMap<>();

        // Check for types and propagate the shapes across the model
        typeCheckKernel(kernel, argTypes, valueTypeMap, stack, functionTable, methodRefMap, lookup);

        List<DialectFunction> funcOps = new ArrayList<>();
        while (!stack.isEmpty()) {
            O k = stack.pop();
            signature = (k instanceof CoreOp.FuncOp f) ? f.funcName() : "kernel";
            rType = functionTable.get(k).rType();
            Map<String, CoreOp.FuncOp> symTable = new HashMap<>();

            // Once we have verified the input code model to have the correct shapes and propagated those shapes for the new operations,
            // we generate a new code model. For the new code model, it uses the symbol table built in the previous process.
            CoreOp.FuncOp funcOp = TileTransformer.transformToTileFunction(k, signature, rType, valueTypeMap, symTable, stack.size());
            if (symbolTable.containsKey(signature)) {
                List<DialectFunction> put = symbolTable.put(signature, symbolTable.get(signature));
                Objects.requireNonNull(put).add(new DialectFunction(null, funcOp));
                symbolTable.put(signature, put);
            } else {
                List<DialectFunction> list = new ArrayList<>();
                list.add(new DialectFunction(methodRefMap.get(k), funcOp));
                symbolTable.put(signature, list);
            }
            funcOps.add(new DialectFunction(methodRefMap.get(k), funcOp));
        }
        return funcOps;
    }

    private static <O extends Op & Op.Invokable> CoreOp.FuncOp transformToTileFunction(O kernel, String signature,
                                                                                       CodeType rType, Map<Value, CodeType> valueTypeMap,
                                                                                       Map<String, CoreOp.FuncOp> symbolTable,
                                                                                       final int functionIndex) {
        // builds a function using the internal code reflection APIs
        CoreOp.FuncOp tileKernel = CoreOp.func(signature, CoreType.functionType(rType)).body(functionBlock -> {
            // List of parameters for the kernel
            List<Value> args = new ArrayList<>();
            for (Block.Parameter param : kernel.body().entryBlock().parameters()) {
                CodeType type = valueTypeMap.get(param);
                if (functionIndex < 1 && type instanceof ConstantType c) {
                    // For all input constants, we built the Tile ConstantOp with its value
                    Op.Result r = functionBlock.add(ArithMathOps.constant(type, c.value()));
                    args.add(r);
                } else {
                    args.add(functionBlock.parameter(type));
                }
            }
            // kernel body
            functionBlock.transformBody(kernel.body(), args, (kernelBlock, op) -> transformToTileOperation(kernelBlock, op, valueTypeMap));
        });

        if (LOWER_TO_SSA) {
            tileKernel = lowerToSSA(tileKernel);
        }
        symbolTable.put(tileKernel.funcName(), tileKernel);
        return tileKernel;
    }

    private static Block.Builder transformToTileOperation(Block.Builder kblock, Op op, Map<Value, CodeType> valueTypeMap) {
        TileBuilderInterpreter tileBuilderInterpreter = new TileBuilderInterpreter(kblock);
        CodeContext cc = kblock.context();
        switch (op) {
            case CoreOp.VarOp varOp -> {
                Value init = cc.getValue(op.operands().getFirst());
                Op.Result r = kblock.add(CoreOp.var(varOp.varName(), init));
                cc.mapValue(op.result(), r);
            }
            case CoreOp.ConstantOp constantOp -> {
                CodeType type = valueTypeMap.get(constantOp);
                if (type instanceof ConstantType c) {
                    Op.Result r = kblock.add(CoreOp.constant(type, c.value()));
                    cc.mapValue(op.result(), r);
                } else {
                    kblock.add(op);
                }
            }
            case JavaOp.InvokeOp iop when iop.invokeReference().refType().equals(TYPE_TILE_CONTEXT) -> {
                Value result = tileBuilderInterpreter.build(op, iop.invokeReference().name(), valueTypeMap);
                if (result != null) {
                    cc.mapValue(op.result(), result);
                }
            }
            case JavaOp.InvokeOp iop when iop.invokeReference().refType().equals(TYPE_TILE) -> {
                Value result = tileBuilderInterpreter.build(op, iop.invokeReference().name(), valueTypeMap);
                if (result != null) {
                    cc.mapValue(op.result(), result);
                }
            }
            case JavaOp.InvokeOp iop when isInvokeFromNumberClass(iop) -> {
                cc.mapValue(op.result(), cc.getValue(op.operands().getFirst()));
            }
            case JavaOp.InvokeOp iop -> {
                JavaOp.InvokeOp invokeOp = JavaOp.invoke(valueTypeMap.get(iop.result()), iop.invokeReference(), cc.getValues(iop.operands()));
                Op.Result result = kblock.add(invokeOp);
                cc.mapValue(op.result(), result);
            }
            default -> kblock.add(op);
        }
        return kblock;
    }

    static boolean isInvokeFromNumberClass(JavaOp.InvokeOp iop) {
        return NUMBER_TYPES.contains(iop.invokeReference().refType());
    }

    /**
     * Lower the input model to SSA representation.
     *
     * @param funcOp Input code model in non-SSA format
     * @return Code model in SSA representation.
     */
    static CoreOp.FuncOp lowerToSSA(CoreOp.FuncOp funcOp) {
        CoreOp.FuncOp loweredCodeModel = funcOp.transform(CodeTransformer.LOWERING_TRANSFORMER);
        return SSA.transform(loweredCodeModel);
    }

    static class TileBuilderInterpreter {
        private final Block.Builder block;

        TileBuilderInterpreter(Block.Builder block) {
            this.block = block;
        }

        public Value build(Op op, String name, Map<Value, CodeType> valueTypeMap) {
            MethodHandle methodHandle;
            try {
                Optional<Method> om = Stream.of(TileBuilderInterpreter.class.getDeclaredMethods())
                        .filter(m -> m.getName().equals(name))
                        .filter(m -> m.isVarArgs() ? m.getParameterCount() / 2 - 1 <= op.operands().size() :
                                m.getParameterCount() / 2 - 1 == op.operands().size()).findFirst();
                methodHandle = MethodHandles.lookup().unreflect(om.orElseThrow(() -> new NoSuchMethodException(name)));
            } catch (ReflectiveOperationException e) {
                throw new IllegalStateException(e);
            }
            List<Object> arguments = new ArrayList<>();
            arguments.add(this);
            arguments.add(valueTypeMap.get(op.result()));
            arguments.add(op.result());
            for (Value o : op.operands()) {
                arguments.add(valueTypeMap.get(o));
                arguments.add(o);
            }
            try {
                return (Value) methodHandle.invokeWithArguments(arguments.toArray(Object[]::new));
            } catch (Throwable e) {
                throw new IllegalStateException(e);
            }
        }

        public Value BIDX(CodeType type, Op.Result result) {
            return block.add(TileOps.bid(0));
        }

        public Value BIDY(CodeType type, Op.Result result) {
            return block.add(TileOps.bid(1));
        }

        public Value BIDZ(CodeType type, Op.Result result) {
            return block.add(TileOps.bid(2));
        }

        public Value BLOCKSX(CodeType type, Op.Result result) {
            return block.add(TileOps.block(0));
        }

        public Value BLOCKSY(CodeType type, Op.Result result) {
            return block.add(TileOps.block(1));
        }

        public Value BLOCKSZ(CodeType type, Op.Result result) {
            return block.add(TileOps.block(2));
        }

        public Value index(CodeType type, Op.Result result,
                           CodeType indexAType, Value indexA) {
            return block.add(TileOps.index(block.context().getValue(indexA)));
        }

        public Value index(CodeType type, Op.Result result,
                           CodeType indexAType, Value indexA,
                           CodeType indexBType, Value indexB) {
            return block.add(TileOps.index(block.context().getValue(indexA),
                    block.context().getValue(indexB)));
        }

        public Value index(CodeType type, Op.Result result,
                           CodeType indexAType, Value indexA,
                           CodeType indexBType, Value indexB,
                           CodeType indexCType, Value indexC) {
            return block.add(TileOps.index(block.context().getValue(indexA),
                    block.context().getValue(indexB),
                    block.context().getValue(indexC)));
        }

        public Value axes(CodeType type, Op.Result result,
                             CodeType indexAType, Value indexA) {
            return block.add(TileOps.axes(block.context().getValue(indexA)));
        }

        public Value axes(CodeType type, Op.Result result,
                             CodeType indexAType, Value indexA,
                             CodeType indexBType, Value indexB) {
            return block.add(TileOps.axes(block.context().getValue(indexA),
                    block.context().getValue(indexB)));
        }

        public Value axes(CodeType type, Op.Result result,
                             CodeType indexAType, Value indexA,
                             CodeType indexBType, Value indexB,
                             CodeType indexCType, Value indexC) {
            return block.add(TileOps.axes(block.context().getValue(indexA),
                    block.context().getValue(indexB),
                    block.context().getValue(indexC)));
        }

        // 1D Indices
        public Value indices(CodeType type, Op.Result result,
                             CodeType indexAType, Value indexA) {
            return block.add(TileOps.indices(block.context().getValue(indexA)));
        }

        // 2D Indices
        public Value indices(CodeType type, Op.Result result,
                             CodeType indexAType, Value indexA,
                             CodeType indexBType, Value indexB) {
            return block.add(TileOps.indices(block.context().getValue(indexA),
                    block.context().getValue(indexB)));
        }

        // 3D Indices
        public Value indices(CodeType type, Op.Result result,
                             CodeType indexAType, Value indexA,
                             CodeType indexBType, Value indexB,
                             CodeType indexCType, Value indexC) {
            return block.add(TileOps.indices(block.context().getValue(indexA),
                    block.context().getValue(indexB),
                    block.context().getValue(indexC)));
        }

        public Value shape(CodeType type, Op.Result result,
                           CodeType shapeAType, Value shapeA) {
            return block.add(TileOps.shape(block.context().getValue(shapeA)));
        }

        public Value shape(CodeType type, Op.Result result,
                           CodeType shapeAType, Value shapeA,
                           CodeType shapeBType, Value shapeB) {
            return block.add(TileOps.shape(block.context().getValue(shapeA),
                    block.context().getValue(shapeB)));
        }

        public Value shape(CodeType type, Op.Result result,
                           CodeType shapeAType, Value shapeA,
                           CodeType shapeBType, Value shapeB,
                           CodeType shapeCType, Value shapeC) {
            return block.add(TileOps.shape(block.context().getValue(shapeA),
                    block.context().getValue(shapeB),
                    block.context().getValue(shapeC)));
        }

        public Value dimMap(CodeType type, Op.Result result,
                            CodeType shapeAType, Value shapeA) {
            return block.add(TileOps.dim(block.context().getValue(shapeA)));
        }

        public Value dimMap(CodeType type, Op.Result result,
                            CodeType shapeAType, Value shapeA,
                            CodeType shapeBType, Value shapeB) {
            return block.add(TileOps.dim(block.context().getValue(shapeA), block.context().getValue(shapeB)));
        }

        public Value dimMap(CodeType type, Op.Result result,
                            CodeType shapeAType, Value shapeA,
                            CodeType shapeBType, Value shapeB,
                            CodeType shapeCType, Value shapeC) {
            return block.add(TileOps.dim(block.context().getValue(shapeA),
                    block.context().getValue(shapeB),
                    block.context().getValue(shapeC)));
        }

        public Value load(CodeType type, Op.Result result,
                          CodeType ptrTile, Value ptr,
                          CodeType dimensionType, Value dimension,
                          CodeType shapeType, Value shape) {
            PtrType ptrType = TileTypeInterpreter.inferPtrType(ptrTile);
            return block.add(TileOps.load(type,
                    block.context().getValue(ptr),
                    block.context().getValue(dimension),
                    block.context().getValue(shape), ptrType.dims()));
        }

        public Value store(CodeType resultType, Op.Result result,
                           CodeType ptrTile, Value ptr,
                           CodeType idType, Value id,
                           CodeType tensorType, Value tensor) {
            PtrType ptrType = TileTypeInterpreter.inferPtrType(ptrTile);
            // Check for implicit cast
            Value tensorResult = checkAndAddConversionIfNeeded(tensor, ptrType, tensorType);
            return block.add(TileOps.store(block.context().getValue(ptr),
                    block.context().getValue(id),
                    block.context().getValue(tensorResult),
                    ptrType.dims()));
        }

        public Value irange(CodeType resultType, Op.Result result,
                            CodeType startIndex, Value start,
                            CodeType endIndex, Value end) {
            return block.add(TileOps.irange(resultType,
                    block.context().getValue(start),
                    block.context().getValue(end)));
        }

        public Value irange(CodeType resultType, Op.Result result,
                            CodeType endIndex, Value end) {
            CoreOp.ConstantOp constantOp = CoreOp.constant(DType.INT, 0);
            block.add(constantOp);
            return block.add(TileOps.irange(resultType, constantOp.result(), block.context().getValue(end)));
        }

        public Value add(CodeType type, Op.Result result,
                         CodeType typeA, Value tensorA,
                         CodeType typeB, Value tensorB) {
            return addOrThrow(type,
                    () -> block.add(ArithMathOps.add(type,
                            block.context().getValue(tensorA),
                            block.context().getValue(tensorB))));
        }

        public Value add(CodeType type, Op.Result result,
                         CodeType typeA, Value tensorA,
                         CodeType typeB, Value tensorB,
                         CodeType roundingType, Value rounding) {
            return addOrThrow(type,
                    () -> block.add(ArithMathOps.add(type,
                            block.context().getValue(tensorA),
                            block.context().getValue(tensorB),
                            block.context().getValue(rounding))));
        }

        public Value sub(CodeType type, Op.Result result,
                         CodeType typeA, Value tensorA,
                         CodeType typeB, Value tensorB) {
            return addOrThrow(type,
                    () -> block.add(ArithMathOps.sub(type,
                            block.context().getValue(tensorA),
                            block.context().getValue(tensorB))));
        }

        public Value sub(CodeType type, Op.Result result,
                         CodeType typeA, Value tensorA,
                         CodeType typeB, Value tensorB,
                         CodeType roundingType, Value rounding) {
            return addOrThrow(type,
                    () -> block.add(ArithMathOps.sub(type,
                            block.context().getValue(tensorA),
                            block.context().getValue(tensorB),
                            block.context().getValue(rounding))));
        }

        public Value mul(CodeType type, Op.Result result,
                         CodeType typeA, Value tensorA,
                         CodeType typeB, Value tensorB) {
            return addOrThrow(type,
                    () -> block.add(ArithMathOps.mul(type, block.context().getValue(tensorA),
                            block.context().getValue(tensorB))));
        }

        public Value mul(CodeType type, Op.Result result,
                         CodeType typeA, Value tensorA,
                         CodeType typeB, Value tensorB,
                         CodeType roundingType, Value rounding) {
            return addOrThrow(type,
                    () -> block.add(ArithMathOps.mul(type,
                            block.context().getValue(tensorA),
                            block.context().getValue(tensorB),
                            block.context().getValue(rounding))));
        }

        public Value cdiv(CodeType type, Op.Result result,
                          CodeType typeA, Value tensorA,
                          CodeType typeB, Value tensorB) {
            return addOrThrow(type, () -> block.add(ArithMathOps.cdiv(type, block.context().getValue(tensorA), block.context().getValue(tensorB))));
        }

        public Value minimum(CodeType type, Op.Result result,
                         CodeType typeA, Value tileA,
                         CodeType typeB, Value tileB) {
            return addOrThrow(type, () -> block.add(
                    ArithMathOps.minimum(type,
                            block.context().getValue(tileA),
                            block.context().getValue(tileB))));
        }

        public Value min(CodeType type, Op.Result result,
                         CodeType typeTile, Value tile) {
            return addOrThrow(type, () ->
                    block.add(ArithMathOps.min(type,
                            block.context().getValue(tile))));
        }

        public Value min(CodeType type, Op.Result result,
                         CodeType typeTile, Value tile,
                         CodeType typeAxes, Value axes,
                         CodeType typeKeepDims, Value keepDims) {

            if (axes.declaringElement() instanceof CoreOp.VarAccessOp.VarLoadOp) {
                throw new IllegalStateException("[Error] Tile.max axes must be passed directly instead of declaring a variable");
            }

            return addOrThrow(type, () ->
                    block.add(ArithMathOps.min(type,
                            block.context().getValue(tile),
                            block.context().getValue(axes),
                            block.context().getValue(keepDims))));
        }

        public Value max(CodeType type, Op.Result result,
                         CodeType typeTile, Value tile) {
            return addOrThrow(type, () ->
                    block.add(ArithMathOps.max(type,
                            block.context().getValue(tile))));
        }

        public Value max(CodeType type, Op.Result result,
                         CodeType typeTile, Value tile,
                         CodeType typeAxes, Value axes,
                         CodeType typeKeepDims, Value keepDims) {

            if (axes.declaringElement() instanceof CoreOp.VarAccessOp.VarLoadOp) {
                throw new IllegalStateException("[Error] Tile.max axes must be passed directly instead of declaring a variable");
            }

            return addOrThrow(type, () ->
                    block.add(ArithMathOps.max(type,
                            block.context().getValue(tile),
                            block.context().getValue(axes),
                            block.context().getValue(keepDims))));
        }

        public Value maximum(CodeType type, Op.Result result,
                         CodeType typeTileA, Value tileA,
                         CodeType typeTileB, Value tileB) {
            return addOrThrow(type, () ->
                    block.add(ArithMathOps.maximum(type,
                            block.context().getValue(tileA),
                            block.context().getValue(tileB))));
        }

        public Value truediv(CodeType type, Op.Result result,
                             CodeType typeA, Value tensorA,
                             CodeType typeB, Value tensorB) {
            return addOrThrow(type, () -> block.add(ArithMathOps.truediv(type,
                    block.context().getValue(tensorA),
                    block.context().getValue(tensorB))));
        }

        public Value truediv(CodeType type, Op.Result result,
                             CodeType typeA, Value tensorA,
                             CodeType typeB, Value tensorB,
                             CodeType typeRounding, Value rounding) {
            return addOrThrow(type, () -> block.add(ArithMathOps.truediv(type,
                    block.context().getValue(tensorA),
                    block.context().getValue(tensorB),
                    block.context().getValue(rounding))));
        }

        public Value numTiles(CodeType type, Op.Result result,
                              CodeType ptrType, Value ptr,
                              CodeType dimensionType, Value dimension,
                              CodeType shapeType, Value shape) {
            return block.add(TileOps.numTiles(type, block.context().getValue(ptr), block.context().getValue(dimension), block.context().getValue(shape)));
        }

        public Value full(CodeType typeResult, Op.Result result,
                          CodeType shapeType, Value shape,
                          CodeType valueType, Value val) {
            return block.add(TileOps.full(typeResult, block.context().getValue(shape), block.context().getValue(val)));
        }

        public Value asType(CodeType typeResult, Op.Result result,
                            CodeType tensorType, Value tensor,
                            CodeType toType, Value toTypeValue) {
            return block.add(TileOps.asType(typeResult, block.context().getValue(tensor)));
        }

        public Value zeros(CodeType typeResult, Op.Result result,
                           CodeType shapeType, Value shape) {
            return block.add(TileOps.zeros(typeResult, block.context().getValue(shape)));
        }

        public Value ones(CodeType typeResult, Op.Result result,
                          CodeType shapeType, Value shape) {
            return block.add(TileOps.ones(typeResult, block.context().getValue(shape)));
        }

        public Value ones(CodeType typeResult, Op.Result result,
                          CodeType shapeType, Value shape,
                          CodeType dType, Value valueDType) {
            return block.add(TileOps.ones(typeResult, block.context().getValue(shape)));
        }

        public Value sum(CodeType typeResult, Op.Result result,
                         CodeType tileType, Value tile) {
            return block.add(TileOps.sum(typeResult,
                    block.context().getValue(tile)));
        }

        public Value sum(CodeType typeResult, Op.Result result,
                         CodeType tileType, Value tile,
                         CodeType dimensionType, Value dimension) {
            return block.add(TileOps.sum(typeResult, block.context().getValue(tile),
                    block.context().getValue(dimension)));
        }

        public Value sum(CodeType typeResult, Op.Result result,
                         CodeType tileType, Value tile,
                         CodeType axesTyle, Value axes,
                         CodeType keepDimsType, Value keepDims) {
            if (axes.declaringElement() instanceof CoreOp.VarAccessOp.VarLoadOp) {
                throw new IllegalStateException("[Error] Tile.max axes must be passed directly instead of declaring a variable");
            }

            return block.add(TileOps.sum(typeResult,
                            block.context().getValue(tile),
                            block.context().getValue(axes),
                            block.context().getValue(keepDims)));
        }

        public Value transpose(CodeType type, Op.Result result,
                               CodeType typeMatrix, Value matrix) {
            return block.add(ArithMathOps.transpose(type, block.context().getValue(matrix)));
        }

        public Value reshape(CodeType type, Op.Result result,
                             CodeType tensorType, Value tensor,
                             CodeType shapeType, Value shape) {
            return block.add(ArithMathOps.reshape(type, block.context().getValue(tensor), block.context().getValue(shape)));
        }

        public Value permute(CodeType type, Op.Result result,
                             CodeType tensorType, Value tensor,
                             CodeType shapeType, Value shape) {
            return block.add(ArithMathOps.permute(type, block.context().getValue(tensor), block.context().getValue(shape)));
        }

        public Value mma(CodeType typeResult, Op.Result result,
                         CodeType tensorTypeA, Value tensorA,
                         CodeType tensorTypeB, Value tensorB,
                         CodeType tensorTypeC, Value tensorC) {
            return block.add(ArithMathOps.mma(block.context().getValue(tensorA), block.context().getValue(tensorB), block.context().getValue(tensorC)));
        }

        public Value arange(CodeType typeResult, Op.Result result,
                            CodeType sizeType, Value size) {
            return block.add(TileOps.arange(typeResult, block.context().getValue(size)));
        }

        public Value arange(CodeType typeResult, Op.Result result,
                            CodeType sizeType, Value size,
                            CodeType dType, Value dTypeValue) {
            return block.add(TileOps.arange(typeResult, dType, block.context().getValue(size)));
        }

        public Value arange(CodeType typeResult, Op.Result result,
                            CodeType sizeType, Value size,
                            CodeType dType, Value dTypeValue,
                            CodeType startType, Value start,
                            CodeType stepType, Value step) {
            return block.add(TileOps.arange(typeResult, dType, block.context().getValue(size), block.context().getValue(start), block.context().getValue(step)));
        }

        public Value arange(CodeType typeResult, Op.Result result,
                            CodeType sizeType, Value size,
                            CodeType dType, Value dTypeValue,
                            CodeType startType, Value start) {
            CoreOp.ConstantOp constant = CoreOp.constant(DType.INT, 1);
            Op.Result cOne = block.add(constant);
            return block.add(TileOps.arange(typeResult, dType, block.context().getValue(size), block.context().getValue(start), block.context().getValue(cOne)));
        }

        public Value gather(CodeType typeResult, Op.Result result,
                            CodeType pointerType, Value pointerValue,
                            CodeType tileIndexType, Value index) {
            // Add offset
            Op.Result loadOffsetValue = addVarOffset(typeResult, pointerValue, index);
            // Add gather
            return block.add(TileOps.gather(typeResult, loadOffsetValue));
        }

        public Value gather(CodeType typeResult, Op.Result result,
                            CodeType pointerType, Value pointerValue,
                            CodeType tileIndexType, Value index,
                            CodeType maskType, Value mask,
                            CodeType paddingType, Value paddingValue) {
            // Add offset
            Op.Result loadOffsetValue = addVarOffset(typeResult, pointerValue, index);
            // Add gather
            return block.add(TileOps.gather(typeResult,
                    loadOffsetValue,
                    block.context().getValue(mask),
                    block.context().getValue(paddingValue)));
        }

        public Value scatter(CodeType typeResult, Op.Result result,
                            CodeType pointerType, Value pointerValue,
                            CodeType tileIndexType, Value index,
                             CodeType tileType, Value tile) {
            // Add offset operation
            Op.Result loadOffsetValue = addVarOffset(tileIndexType, pointerValue, index);
            // Add scatter operation
            return block.add(TileOps.scatter(loadOffsetValue, block.context().getValue(tile)));
        }

        public Value scatter(CodeType typeResult, Op.Result result,
                             CodeType pointerType, Value pointerValue,
                             CodeType tileIndexType, Value index,
                             CodeType tileType, Value tile,
                             CodeType maskType, Value maskValue) {
            // Add offset operation
            Op.Result loadOffsetValue = addVarOffset(tileIndexType, pointerValue, index);
            // Add scatter operation
            return block.add(TileOps.scatter(loadOffsetValue,
                    block.context().getValue(tile),
                    block.context().getValue(maskValue)));
        }

        public Value lessThan(CodeType typeResult, Op.Result result,
                              CodeType aType, Value aValue,
                              CodeType bType, Value bValue) {
            return block.add(ArithMathOps.lessThan(typeResult,
                    block.context().getValue(aValue),
                    block.context().getValue(bValue)));
        }

        public Value greaterThan(CodeType typeResult, Op.Result result,
                              CodeType aType, Value aValue,
                              CodeType bType, Value bValue) {
            return block.add(ArithMathOps.greaterThan(typeResult,
                    block.context().getValue(aValue),
                    block.context().getValue(bValue)));
        }

        public Value and(CodeType typeResult, Op.Result result,
                                 CodeType aType, Value aValue,
                                 CodeType bType, Value bValue) {
            return block.add(ArithMathOps.and(typeResult,
                    block.context().getValue(aValue),
                    block.context().getValue(bValue)));
        }

        public Value or(CodeType typeResult, Op.Result result,
                         CodeType aType, Value aValue,
                         CodeType bType, Value bValue) {
            return block.add(ArithMathOps.or(typeResult,
                    block.context().getValue(aValue),
                    block.context().getValue(bValue)));
        }

        public Value exp(CodeType typeResult, Op.Result result,
                        CodeType tileType, Value tile) {
            return block.add(ArithMathOps.exp(typeResult, block.context().getValue(tile)));
        }

        public Value exp(CodeType typeResult, Op.Result result,
                         CodeType tileType, Value tile,
                         CodeType roundingType, Value rounding) {
            return block.add(ArithMathOps.exp(typeResult,
                    block.context().getValue(tile),
                    block.context().getValue(rounding)));
        }

        public Value exp2(CodeType typeResult, Op.Result result,
                         CodeType tileType, Value tile) {
            return block.add(ArithMathOps.exp2(typeResult, block.context().getValue(tile)));
        }

        public Value where(CodeType typeResult, Op.Result result,
                           CodeType condType, Value cond,
                           CodeType aType, Value aValue,
                           CodeType bType, Value bValue) {
            return block.add(TileOps.where(typeResult,
                    block.context().getValue(cond),
                    block.context().getValue(aValue),
                    block.context().getValue(bValue)));
        }

        public Value sqrt(CodeType typeResult, Op.Result result,
                          CodeType tileType, Value tile) {
            return block.add(ArithMathOps.sqrt(typeResult, block.context().getValue(tile)));
        }

        public Value sqrt(CodeType typeResult, Op.Result result,
                          CodeType tileType, Value tile,
                          CodeType roundingType, Value rounding) {
            return block.add(ArithMathOps.sqrt(typeResult,
                    block.context().getValue(tile),
                    block.context().getValue(rounding)));
        }

        public Value rsqrt(CodeType typeResult, Op.Result result,
                          CodeType tileType, Value tile) {
            return block.add(ArithMathOps.rsqrt(typeResult, block.context().getValue(tile)));
        }

        public Value log(CodeType typeResult, Op.Result result,
                           CodeType tileType, Value tile) {
            return block.add(ArithMathOps.log(typeResult, block.context().getValue(tile)));
        }

        public Value log2(CodeType typeResult, Op.Result result,
                           CodeType tileType, Value tile) {
            return block.add(ArithMathOps.log2(typeResult, block.context().getValue(tile)));
        }

        private Op.Result addVarOffset(CodeType typeResult, Value pointerValue, Value index) {
            Op offsetOp = TileOps.offsetIndex(typeResult, block.context().getValue(pointerValue), block.context().getValue(index));
            Op.Result offsetValue = block.add(offsetOp);
            String varName = ThreadLocalRandom.current()
                    .ints(5, 'a', 'z')
                    .collect(StringBuilder::new, StringBuilder::appendCodePoint, StringBuilder::append)
                    .toString();
            CoreOp.VarOp varOp = CoreOp.var(varName, offsetValue);
            Op.Result varOffsetValue = block.add(varOp);
            return block.add(CoreOp.varLoad(varOffsetValue));
        }

        private CoreOp.VarOp getTensorVarOp(Op op) {
            return switch (op) {
                case CoreOp.VarOp varOp -> varOp;
                default -> getTensorVarOp((Op) op.operands().getFirst().declaringElement());
            };
        }

        private Value addConversionOp(TileType tt, Value tensor, CodeType dType) {
            // We need a conversion op
            TileType convType = new TileType(DType.FLOAT, tt.shape());
            Op.Result convResult = block.add(TileOps.convert(convType, block.context().getValue(tensor)));

            // search tensor varOp
            CoreOp.VarOp tensorVarOp = getTensorVarOp((Op) tensor.declaringElement());

            Op.Result varValue = block.add(CoreOp.var(tensorVarOp.varName() + "_conv", convType, convResult));
            return block.add(CoreOp.varLoad(varValue));
        }

        private Value checkAndAddConversionIfNeeded(Value tensor, PtrType ptrType, CodeType tensorType) {
            if (tensorType instanceof TileType tt && tt.dType().equals(ptrType.rType())) {
                return tensor;
            } else if (ptrType.rType().equals(DType.FLOAT) && tensorType instanceof TileType tt && !(tt.dType().equals(DType.FLOAT))) {
                return addConversionOp(tt, tensor, DType.FLOAT);
            } else if (ptrType.rType().equals(DType.FLOAT16) && tensorType instanceof TileType tt && !(tt.dType().equals(DType.FLOAT))) {
                return addConversionOp(tt, tensor, DType.FLOAT16);
            }
            return tensor;
        }

        private Value addOrThrow(CodeType type, Supplier<Value> supplier) {
            if (type instanceof PtrType || type instanceof TileType t && t.dType() instanceof PtrType) {
                throw new IllegalStateException("Not supported yet");
            } else {
                return supplier.get();
            }
        }
    }

    static final CodeType TYPE_TILE_CONTEXT = JavaType.type(TileContext.class);
    static final CodeType TYPE_TILE = JavaType.type(Tile.class);
    static final CodeType TYPE_J_L_MATH = JavaType.type(Math.class);
    static final CodeType TYPE_J_NUMBER_INTEGER = JavaType.type(Integer.class);
    static final CodeType TYPE_J_NUMBER_FLOAT = JavaType.type(Float.class);
    static final CodeType TYPE_J_NUMBER_DOUBLE = JavaType.type(Double.class);
    static final CodeType TYPE_J_NUMBER_SHORT = JavaType.type(Short.class);
    static final CodeType TYPE_J_NUMBER_LONG = JavaType.type(Long.class);
    static final Set<CodeType> NUMBER_TYPES = Set.of(TYPE_J_NUMBER_INTEGER, TYPE_J_NUMBER_FLOAT, TYPE_J_NUMBER_DOUBLE, TYPE_J_NUMBER_LONG, TYPE_J_NUMBER_SHORT);

    private static boolean isTypePromotionValid(CodeType fromType, CodeType toType) {
        if (fromType.equals(toType)) {
            return true;
        } else if (fromType.equals(DType.FLOAT16) && toType.equals(DType.FLOAT)) {
            return true;
        }
        throw new IllegalStateException("Type conversion not supported: " + fromType + " -> " + toType);
    }

    private static CodeType foldType(JavaOp.BinaryOp binaryOp, CodeType typeA, CodeType typeB) {
        if (typeA instanceof ConstantType a && typeB instanceof ConstantType b) {
            if (a.value() instanceof Integer && b.value() instanceof Integer) {
                return new ConstantType(DType.INT, BinaryOps.evaluate(binaryOp, (Integer) a.value(), (Integer) b.value()));
            }
        }
        return binaryOp.resultType();
    }

    private record FunctionTable(CodeType rType, List<? extends CodeType> argTypes) {
    }

    private static <O extends Op & Op.Invokable> void typeCheckKernel(O kernel, List<? extends CodeType> argTypes,
                                                                      Map<Value, CodeType> valueTypeMap,
                                                                      Deque<O> stack,
                                                                      Map<O, FunctionTable> functionTable,
                                                                      Map<O, MethodRef> methodRefMap,
                                                                      MethodHandles.Lookup lookup) {
        kernel.elements().forEach(codeElement -> {
            if (!(codeElement instanceof Op op)) {
                return;
            }
            switch (op) {
                case Op.Invokable functionOp -> {
                    List<Block.Parameter> parameters = functionOp.body().entryBlock().parameters();
                    for (int i = 0; i < parameters.size(); i++) {
                        valueTypeMap.put(parameters.get(i), argTypes.get(i));
                    }
                }
                case CoreOp.VarOp _, CoreOp.VarAccessOp.VarLoadOp _ -> {
                    Value init = op.operands().getFirst();
                    // pass through this value using the valueTypeMap
                    valueTypeMap.put(op.result(), valueTypeMap.get(init));
                }
                case CoreOp.VarAccessOp.VarStoreOp varStoreOp -> {
                    Value var = varStoreOp.operands().getFirst();
                    CodeType varType = valueTypeMap.get(var);
                    Value v = op.operands().get(1);
                    CodeType vType = valueTypeMap.get(v);

                    // check type promotion for Tensors
                    if (varType instanceof TileType t1 && vType instanceof TileType t2) {
                        CodeType toType = t1.dType();
                        CodeType fromType = t2.dType();
                        // Promotion: F16 to F32
                        if (!isTypePromotionValid(fromType, toType)) {
                            throw new IllegalArgumentException("incompatible types to be stored: " + varType + " != " + vType);
                        }
                    } else if (!varType.equals(vType)) {
                        throw new IllegalArgumentException("incompatible types to be stored: " + varType + " != " + vType);
                    }
                }
                case CoreOp.ConstantOp constantOp -> {
                    valueTypeMap.put(op.result(), new ConstantType(op.result().type(), constantOp.value()));
                }
                case JavaOp.InvokeOp iop when iop.invokeReference().refType().equals(TYPE_TILE_CONTEXT) -> {
                    CodeType t = checkWithTypeInterpreter(op, iop.invokeReference().name(), valueTypeMap);
                    valueTypeMap.put(op.result(), t);
                }
                case JavaOp.InvokeOp iop when iop.invokeReference().refType().equals(TYPE_TILE) -> {
                    CodeType t = checkWithTypeInterpreter(op, iop.invokeReference().name(), valueTypeMap);
                    valueTypeMap.put(op.result(), t);
                }
                case JavaOp.BinaryOp binaryOp -> {
                    Value left = binaryOp.lhsOperand();
                    Value right = binaryOp.rhsOperand();
                    CodeType codeTypeA = valueTypeMap.get(left);
                    CodeType codeTypeB = valueTypeMap.get(right);
                    valueTypeMap.put(op.result(), foldType(binaryOp, codeTypeA, codeTypeB));
                }
                case JavaOp.UnaryOp _ -> {
                    CodeType t = checkWithTypeInterpreter(op, externalizeOpName(op), valueTypeMap);
                    valueTypeMap.put(op.result(), t); // this is the way it should be done: shall we model a CodeType that is not constant?
                }
                case JavaOp.InvokeOp iop when iop.invokeReference().refType().equals(TYPE_J_L_MATH) -> {
                    for (Value v : op.operands()) {
                        valueTypeMap.put(op.result(), valueTypeMap.get(v));
                    }
                }
                case JavaOp.InvokeOp iop when isAssignable(MethodHandles.lookup(), iop.invokeReference().refType(), Number.class) -> {
                    if (iop.invokeReference().name().equals("valueOf")) {
                        Value v = op.operands().getFirst();
                        valueTypeMap.put(op.result(), valueTypeMap.get(v));
                    } else {
                        throw new IllegalArgumentException("incompatible types to be stored: " + iop.invokeReference());
                    }
                }
                case JavaOp.FieldAccessOp.FieldLoadOp fieldLoadOp -> {
                    if (!fieldLoadOp.operands().isEmpty()) {
                        throw new IllegalStateException("field load op not supported");
                    }
                    Field f;
                    try {
                        f = fieldLoadOp.fieldReference().resolveToField(MethodHandles.lookup());
                    } catch (ReflectiveOperationException e) {
                        throw new IllegalStateException("could not resolve field load op", e);
                    }
                    Object valueField;
                    try {
                        valueField = f.get(null);
                    } catch (IllegalAccessException e) {
                        throw new IllegalStateException("could not access field load op", e);
                    }
                    valueTypeMap.put(op.result(), new ConstantType(JavaType.type(f.getType()), valueField));
                }
                case JavaOp.CompareOp _ -> {
                }
                case CoreOp.ReturnOp returnOp -> {
                    // if we have multiple returns for the same function, we need to check that those returns
                    // are compatible.
                    CodeType codeType = valueTypeMap.get(kernel.result());
                    CodeType returnType = returnOp.operands().isEmpty() ? JavaType.VOID : valueTypeMap.get(returnOp.operands().getFirst());
                    if (codeType != null && returnType instanceof ConstantType c && c.value() instanceof CodeType ct && !c.equals(codeType)) {
                        throw new IllegalArgumentException("incompatible types to be stored: " + returnType + " != " + codeType);
                    }
                    valueTypeMap.put(kernel.result(), returnType);
                }
                case JavaOp.ForOp forLoopOp -> {
                    // Check for counted loops.
                    // We can process:
                    // - Init value is a constant
                    // - Loop bound is an invariant, and we assume a constant value
                    // - Induction variable is not modified by the body (only the update block)
                    boolean check = TileForLoopInfo.check(forLoopOp, valueTypeMap);
                    if (!check) {
                        throw new IllegalArgumentException("Counted loop not found");
                    }

                    CodeType t = forLoopOp.initBody().yieldType();
                    if (t instanceof VarType varType && varType.valueType().equals(DType.INT)) {
                        for (Body b : List.of(forLoopOp.condBody(), forLoopOp.updateBody(), forLoopOp.loopBody())) {
                            valueTypeMap.put(b.entryBlock().parameters().getFirst(), DType.INT);
                        }
                    } else {
                        throw new IllegalArgumentException("incompatible types to be stored: " + forLoopOp);
                    }
                }
                case JavaOp.EnhancedForOp enhancedForOp -> {
                    // taken from the Triton experiment
                    CodeType t = enhancedForOp.initBody().yieldType();
                    if (t instanceof VarType varType && varType.valueType().equals(DType.INT)) {
                        for (Body b : List.of(enhancedForOp.loopBody())) {
                            valueTypeMap.put(b.entryBlock().parameters().getFirst(), DType.INT);
                        }
                    } else {
                        throw new IllegalArgumentException("incompatible types to be stored: " + enhancedForOp);
                    }
                }
                case JavaOp.InvokeOp invokeOp -> {
                    O functionOp = null;
                    try {
                        if (invokeOp.invokeReference().resolveToMethod(lookup) instanceof Method m
                                && Op.ofMethod(m) instanceof Optional<CoreOp.FuncOp> optionalFuncOp
                                && optionalFuncOp.isPresent()) {
                            functionOp = (O) optionalFuncOp.get();
                        }
                        if (functionOp == null) {
                            throw new IllegalArgumentException("Function can't be null: " + invokeOp.invokeReference().name());
                        }

                        List<CodeType> paramTypes = invokeOp.operands().stream().map(valueTypeMap::get).collect(Collectors.toList());
                        FunctionTable cachedTable = functionTable.get(functionOp);
                        if (cachedTable != null && !cachedTable.argTypes().equals(paramTypes)) {
                            throw new IllegalArgumentException("function arg types do not match: " + functionOp);
                        }

                        if (!functionTable.containsKey(functionOp)) {
                            methodRefMap.put(functionOp, invokeOp.invokeReference());
                            functionTable.put(functionOp, null);  // we insert it into the hashmap to avoid repetitions
                            stack.push(functionOp);   // add new function into the stack
                            typeCheckKernel(functionOp, paramTypes, valueTypeMap, stack, functionTable, methodRefMap, lookup);
                            functionTable.put(functionOp, new FunctionTable(valueTypeMap.get(functionOp.result()), paramTypes));
                        } else {
                            // If the function is already in the functionTable, we need to add priority to this method.
                            // Thus, we move it on top of the stack (no need to revisit, since the analysis has been done at this point).
                            if (stack.remove(functionOp)) {
                                stack.push(functionOp);
                            }
                        }
                        valueTypeMap.put(invokeOp.result(), valueTypeMap.get(functionOp.result()));
                    } catch (ReflectiveOperationException e) {
                        throw new IllegalStateException("could not resolve function op", e);
                    }
                }
                case CoreOp.YieldOp _ -> {
                    // empty
                }
                case JavaOp.ContinueOp _ -> {
                    // empty
                }
                case JavaOp.ConvOp _ -> {
                    // empty
                }
                default -> throw new IllegalStateException("Unexpected value: " + op);
            }
        });
    }

    static Type classTypeToTypeOrThrow(MethodHandles.Lookup lookup, ClassType classType) {
        try {
            return classType.resolve(lookup);
        } catch (ReflectiveOperationException e) {
            throw new RuntimeException(e);
        }
    }

    static boolean isAssignable(MethodHandles.Lookup lookup, CodeType codeType, Class<?>... classes) {
        if (codeType instanceof ClassType classType) {
            Type type = classTypeToTypeOrThrow(lookup, classType);
            return Arrays.stream(classes).anyMatch(clazz -> clazz.isAssignableFrom((Class<?>) type));
        } else if (codeType instanceof PrimitiveType) {
            return Arrays.stream(classes).anyMatch(clazz ->
                    (codeType == JavaType.FLOAT && clazz.equals(float.class))
                            || (codeType == JavaType.DOUBLE && clazz.equals(double.class))
                            || (codeType == JavaType.INT && clazz.equals(int.class))
                            || (codeType == JavaType.LONG && clazz.equals(long.class))
                            || (codeType == JavaType.SHORT && clazz.equals(short.class))
                            || (codeType == JavaType.CHAR && clazz.equals(char.class))
                            || (codeType == JavaType.BYTE && clazz.equals(byte.class))
                            || (codeType == JavaType.BOOLEAN && clazz.equals(boolean.class))
                            || (codeType == JavaType.VOID && clazz.equals(void.class))
            );
        }
        return false;
    }

    static String externalizeOpName(Op op) {
        return (op instanceof ExternalizedOp.Externalizable externalizable) ? externalizable.externalizeOpName() : op.getClass().getName();
    }

    // Transform the kernel name and arguments into the a kernel signature
    static String signature(String name, CodeType rType, List<? extends CodeType> argTypes) {
        StringBuilder sb = new StringBuilder(name);

        for (CodeType argType : argTypes) {
            sb.append("_");
            if (argType instanceof ConstantType ct) {
                sb.append(ct.value());
            } else {
                sb.append(argType);
            }
        }
        sb.append("_");
        sb.append(rType);
        return sb.toString();
    }

    static boolean isMethodFromTileDialect(Method m, Op op) {
        if (!Modifier.isStatic(m.getModifiers())) {
            // is an instance method: number of params must match operands size + 1
            return m.getParameterCount() == op.operands().size() + 1;
        }
        // static method checks
        return m.isVarArgs() ? m.getParameterCount() <= op.operands().size() : m.getParameterCount() == op.operands().size();
    }

    static CodeType checkWithTypeInterpreter(Op op, String name, Map<Value, CodeType> valueTypeMap) {
        final MethodHandle mh;
        try {
            Optional<Method> optionalMethod = Stream.of(TileTypeInterpreter.class.getDeclaredMethods())
                    .filter(m -> m.getName().equals(name))
                    .filter(m -> isMethodFromTileDialect(m, op))
                    .findFirst();
            mh = MethodHandles.lookup().unreflect(optionalMethod.orElseThrow(() -> new NoSuchMethodException(name)));
        } catch (ReflectiveOperationException e) {;
            throw new RuntimeException(e);
        }

        List<CodeType> operandTypes = op.operands().stream().map(valueTypeMap::get).toList();
        try {
            return (CodeType) mh.invokeWithArguments(operandTypes.toArray(Object[]::new));
        } catch (Throwable e) {
            throw new RuntimeException(e.getMessage());
        }
    }

    static class TileTypeInterpreter {
        private TileTypeInterpreter() {
        }

        // int BID{X|Y|Z}()
        public static CodeType BIDX() {
            return DType.INT;
        }

        public static CodeType BIDY() {
            return DType.INT;
        }

        public static CodeType BIDZ() {
            return DType.INT;
        }

        // int BLOCK{X|Y|Z}()
        public static CodeType BLOCKSX() {
            return DType.INT;
        }

        public static CodeType BLOCKSY() {
            return DType.INT;
        }

        public static CodeType BLOCKSZ() {
            return DType.INT;
        }

        public static IndexType index(CodeType... index) {
            if (index.length == 0) {
                throw new IllegalArgumentException("Call to TileContext.index() can't be empty");
            }
            // check
            for (CodeType ct : index) {
                if (!isValidIndex(ct)) {
                    throw new IllegalArgumentException("Call to TileContext.index() must have primitive|constant values. Found: " + ct);
                }
            }
            return new IndexType(index);
        }

        public static IndicesType indices(CodeType... tileIndices) {
            if (tileIndices.length == 0) {
                throw new IllegalArgumentException("Call to TileContext.indices() can't be empty");
            }
            // check
            for (CodeType ct : tileIndices) {
                if (!isTileIndicesValid(ct)) {
                    throw new IllegalArgumentException("Call to TileContext.indices() must have primitive or tile values: " + ct);
                }
            }
            return new IndicesType(tileIndices);
        }

        public static AxesType axes(CodeType... axes) {
            if (axes.length == 0) {
                throw new IllegalArgumentException("Call to TileContext.axes() can't be empty");
            }
            // check
            for (CodeType ct : axes) {
                if (!isValidIndex(ct)) {
                    throw new IllegalArgumentException("Call to TileContext.axes() must have primitive|constant values. Found: " + ct);
                }
            }
            return new AxesType(axes);
        }

        public static ShapeType shape(CodeType... shape) {
            if (shape.length == 0) {
                throw new IllegalArgumentException("Shape must not be empty");
            }
            ConstantType[] shapeDims = new ConstantType[shape.length];
            int i = 0;
            for (CodeType codeType : shape) {
                if (codeType instanceof ConstantType c) {
                    shapeDims[i++] = c;
                } else {
                    throw new IllegalArgumentException("shape is not a list type: " + shape);
                }
            }
            return new ShapeType(shapeDims);
        }

        public static DimType dimMap(CodeType... dim) {
            if (dim.length == 0) {
                throw new IllegalArgumentException("Shape must not be empty");
            }
            ConstantType[] dimMap = new ConstantType[dim.length];
            int i = 0;
            for (CodeType codeType : dim) {
                if (codeType instanceof ConstantType c) {
                    dimMap[i++] = c;
                } else {
                    throw new IllegalArgumentException("shape is not a list type: " + dim);
                }
            }
            return new DimType(dimMap);
        }

        public static TileType load(CodeType ptrTile, CodeType dimension, CodeType shape) {
            PtrType ptr = inferPtrType(ptrTile);
            if (shape instanceof ShapeType shapeType) {
                check(ptr.dims().size(), shapeType.shapes().size(), "load");
                return new TileType(ptr.rType(), shapeType.shapes());
            } else if (shape instanceof ConstantType constantType) {
                check(ptr.dims().size(), 1, "load");
                return new TileType(ptr.rType(), List.of((Integer) constantType.value()));
            } else {
                throw new IllegalArgumentException("shape for a load operation must be a constant type or a shape type");
            }
        }

        // store(arrayBuffer, id, tensor)
        public static void store(CodeType ptrTile, CodeType id, CodeType tensor) {
            PtrType ptr = inferPtrType(ptrTile);
            if (tensor instanceof TileType tensorType) {
                check(ptr.dims().size(), tensorType.shape().size(), "store");
            } else {
                throw new IllegalArgumentException("tensor must be a TileType");
            }
        }

        public static CodeType irange(CodeType startIndex, CodeType endIndex) {
            return DType.INT;
        }

        public static CodeType irange(CodeType endIndex) {
            return DType.INT;
        }

        public static CodeType add(CodeType t1, CodeType t2) {
            return binary(inferConstantType(t1), inferConstantType(t2));
        }

        public static CodeType add(CodeType t1, CodeType t2, CodeType roundingMode) {
            return checkTileFloat(binary(inferConstantType(t1), inferConstantType(t2)), roundingMode);
        }

        public static CodeType sub(CodeType t1, CodeType t2) {
            return binary(inferConstantType(t1), inferConstantType(t2));
        }

        public static CodeType sub(CodeType t1, CodeType t2, CodeType rounding) {
            return checkTileFloat(binary(inferConstantType(t1), inferConstantType(t2)), rounding);
        }

        public static CodeType mul(CodeType t1, CodeType t2) {
            return binary(inferConstantType(t1), inferConstantType(t2));
        }

        public static CodeType mul(CodeType t1, CodeType t2, CodeType rounding) {
            return checkTileFloat(binary(inferConstantType(t1), inferConstantType(t2)), rounding);
        }

        public static CodeType div(CodeType t1, CodeType t2) {
            return binary(inferConstantType(t1), inferConstantType(t2));
        }

        public static CodeType mod(CodeType t1, CodeType t2) {
            return binary(inferConstantType(t1), inferConstantType(t2));
        }

        public static CodeType cdiv(CodeType t1, CodeType t2) {
            return DType.INT;
        }

        public static CodeType numTiles(CodeType ptrTile, CodeType dimension, CodeType tileSize) {
            PtrType ptr = inferPtrType(ptrTile);
            int numDimensionsInputData = ptr.dims().size();
            int dimAccess;
            if (dimension instanceof ConstantType constantType && constantType.value() instanceof Integer i) {
                dimAccess = i;
            } else {
                throw new IllegalArgumentException("Invalid dimension type: " + dimension);
            }
            if (numDimensionsInputData < dimAccess) {
                throw new IllegalArgumentException("Invalid dimension size: " + numDimensionsInputData);
            }
            if (tileSize instanceof ShapeType shapeType) {
                // Compute the num tiles as constant value
                // using the input shape
                List<Integer> list = shapeType.shapes();
                Integer tensorSize = list.get(dimAccess);
                int val = ptr.dims().get(dimAccess);
                return new ConstantType(DType.INT, val / tensorSize);
            } else if (tileSize instanceof ConstantType c) {
                // compute the num tiles using the input constant value
                Integer tensorSize = (Integer) c.value();
                int val = ptr.dims().get(dimAccess);
                return new ConstantType(DType.INT, val / tensorSize);
            } else {
                throw new IllegalArgumentException("[Error in numTile operation] Expected a ShapeType, but found: " + tileSize.getClass());
            }
        }

        public static CodeType full(CodeType shapeCodeType, CodeType value) {
            CodeType codeType = inferConstantType(shapeCodeType);
            if (codeType instanceof ShapeType shapeType) {
                return new TileType(DType.FLOAT, shapeType.shapes());
            } else if (codeType instanceof ConstantType constantType && constantType.value() instanceof Integer i) {
                return new TileType(DType.FLOAT, List.of(i));
            } else {
                throw new IllegalArgumentException("Invalid dimension type for the full operation " + shapeCodeType.getClass());
            }
        }

        public static CodeType zeros(CodeType shape) {
            return tileConstructValidation(shape);
        }

        public static CodeType zeros(CodeType shape, CodeType dType) {
            return tileConstructValidation(shape, dType);
        }

        public static CodeType ones(CodeType shape) {
            return tileConstructValidation(shape);
        }

        public static CodeType ones(CodeType shape, CodeType dType) {
            return tileConstructValidation(shape, dType);
        }

        public static CodeType asType(CodeType tile, CodeType toType) {
            if (tile instanceof TileType tileType && toType instanceof ConstantType constantType) {
                return new TileType(getCodeType(constantType.value()), tileType.shape());
            }
            throw new IllegalArgumentException("tensor must be a tensor type");
        }


        public static CodeType sum(CodeType tile) {
            return reduceWholeTile(tile);
        }

        public static CodeType sum(CodeType tile, ConstantType axis) {
            return reduce(inferConstantType(tile), axis);
        }

        public static CodeType sum(CodeType tile, CodeType axis, CodeType keepDims) {
            return reduceCodeType(tile, axis, keepDims, "max");
        }

        public static CodeType arange(ConstantType sizeType, CodeType type) {
            if (type instanceof ConstantType constantType && constantType.value() instanceof CodeType ct) {
                return new TileType(ct, List.of((Integer) sizeType.value()));
            }
            throw new IllegalArgumentException("type must be a constant type");
        }

        // When dType is not passed, then we build a new Tile of type FLOAT
        public static CodeType arange(ConstantType sizeType) {
            // arange is an integral type
            return new TileType(DType.INT, List.of((Integer) sizeType.value()));
        }

        public static CodeType arange(ConstantType sizeType, CodeType dType, ConstantType start) {
            // We use the start when building the new code tree (transform)
            return arange(sizeType, dType);
        }

        public static CodeType arange(ConstantType sizeType, CodeType dType, ConstantType start, ConstantType step) {
            // We use the start and end when building the new code tree (transform)
            return arange(sizeType, dType);
        }


        public static CodeType binary(CodeType a, CodeType b) {
            if (a instanceof TileType ta && b instanceof TileType tb) {
                return checkTileTypes(ta, tb);
            } else if (a instanceof TileType ta) {
                return new TileType(checkScalarTypes(ta.dType(), b), ta.shape());
            } else if (b instanceof TileType tb) {
                return new TileType(checkScalarTypes(a, tb.dType()), tb.shape());
            } else {
                return checkScalarTypes(a, b);
            }
        }

        public static TileType transpose(CodeType matrix) {
            var tensor = inferConstantType(matrix);
            if (tensor instanceof TileType tensorType) {
                List<Integer> shape = transposeShape(tensorType.shape());
                return new TileType(tensorType.dType(), shape);
            } else {
                throw new IllegalArgumentException("matrix must be a tensor type, but found " + matrix.getClass());
            }
        }

        public static TileType reshape(CodeType codeType, CodeType reshapeDims) {
            var tensor = inferConstantType(codeType);
            var dims = inferReshapeDims(reshapeDims);
            if (tensor instanceof TileType tensorType) {
                List<Integer> shape = tensorType.shape();
                List<Integer> newShape = dims.shapes();
                int originalShape = shape.stream().reduce(1, (a, b) -> a * b);
                int newShapeSize = newShape.stream().reduce(1, (a, b) -> a * b);
                if (originalShape != newShapeSize) {
                    throw new IllegalArgumentException("reshape dimensions must be the same size: " + originalShape + " != " + newShapeSize);
                }
                return new TileType(tensorType.dType(), newShape);
            }
            throw new IllegalArgumentException("Reshape input must be a tensor type, but found " + tensor.getClass());
        }

        public static TileType permute(CodeType codeType, CodeType reshapeDims) {
            var tensor = inferConstantType(codeType);
            var permuteShape = inferDims(reshapeDims);
            if (tensor instanceof TileType tensorType) {
                List<Integer> shape = tensorType.shape();
                List<Integer> permuteList = permuteShape.dims();
                List<Integer> resultShape = new ArrayList<>();
                Set<Integer> check = new HashSet<>();
                if (shape.size() != permuteList.size()) {
                    throw new IllegalStateException("permute dimensions must be the same size: " + shape.size() + " != " + permuteList.size());
                }
                for (int i = 0; i < shape.size(); i++) {
                    if (check.contains(permuteList.get(i))) {
                        throw new IllegalStateException("The permute list can't contain duplicates");
                    }
                    if (permuteList.get(i) < 0 || permuteList.get(i) > shape.size()) {
                        throw new IllegalStateException("Permute values must be defined within the input tensor list shape indices: " + permuteList.get(i));
                    }
                    check.add(permuteList.get(i));
                    resultShape.add(shape.get(permuteList.get(i)));
                }
                return new TileType(tensorType.dType(), resultShape);
            }
            throw new IllegalArgumentException("Reshape input must be a tensor type, but found " + tensor.getClass());
        }

        public static TileType mma(CodeType codeTypeA, CodeType codeTypeB, CodeType codeTypeC) {
            CodeType ta = inferConstantType(codeTypeA);
            CodeType tb = inferConstantType(codeTypeB);
            CodeType accA = inferConstantType(codeTypeC);

            // to perform a mma operation, the required shapes are as follows:
            // assuming tensorA = tm x tk
            //          codeTypeB = tk x tn
            // Then, the resulting (acc) must be of shape: tm x tk
            // We also assume that MMA operations are performed with 2D tile shapes

            if (ta instanceof TileType tensorA && tb instanceof TileType tensorB && accA instanceof TileType tensorC) {
                List<Integer> dimA = tensorA.shape();
                List<Integer> dimB = tensorB.shape();
                List<Integer> dimC = tensorC.shape();

                // mma operations are performed on 2D tensors
                if (isMMADimensionCompatible(dimA, dimB, dimC) && isMMAShapeCompatible(dimA, dimB, dimC)) {
                    return new TileType(tensorA.dType(), tensorC.shape());
                } else {
                    throw new IllegalArgumentException("Incompatible tensor shapes for performing the MMA operation");
                }
            } else {
                throw new IllegalArgumentException("input types must be a tensorA type");
            }
        }

        public static TileType gather(CodeType pointerTensor, CodeType index) {
            if (pointerTensor instanceof TileType tt && tt.dType() instanceof PtrType ptrType && index instanceof TileType tileType) {
                return new TileType(ptrType.rType(), tileType.shape());
            } else if (pointerTensor instanceof TileType tt && tt.dType() instanceof PtrType ptrType && index instanceof IndicesType indicesType) {
                List<CodeType> indices = indicesType.indexes();
                // The list size must be equal to the rank ptr
                if (ptrType.rank() != indices.size()) {
                    throw new IllegalStateException("Tensor rank must be equal to indices size");
                }

                // Convert all indices to list of shapes
                // Scalar   : {}
                // Tiles 1D : {x}
                // Tiles 2D : {x, y}
                // ...
                List<List<Integer>> shapes = new ArrayList<>();
                for (CodeType ct: indices) {
                    if (ct instanceof TileType tileType) {
                        shapes.add(tileType.shape());
                    } else if (ct instanceof PrimitiveType) {
                        // add scalar empty list
                        shapes.add(List.of());
                    }
                }
                return new TileType(ptrType.rType(), broadcastShapes(shapes));

            }
            throw new IllegalStateException("Expected a TypeTile<PtrTrype>");
        }

        public static TileType gather(CodeType pointerTensor, CodeType index, CodeType mask, CodeType paddingValue) {
            return gather(pointerTensor, index);
        }

        public static void scatter(CodeType pointer, CodeType index, CodeType tile) {
        }

        public static void scatter(CodeType pointer, CodeType index, CodeType tile, CodeType mask) {
        }

        public static CodeType lessThan(CodeType typeA, CodeType typeB) {
            return checkTileShapeComparisonOperation(typeA, typeB);
        }

        public static CodeType greaterThan(CodeType typeA, CodeType typeB) {
            return checkTileShapeComparisonOperation(typeA, typeB);
        }

        public static CodeType and(CodeType typeA, CodeType typeB) {
            return checkTileShapeComparisonOperation(typeA, typeB);
        }

        public static CodeType or(CodeType typeA, CodeType typeB) {
            return checkTileShapeComparisonOperation(typeA, typeB);
        }

        public static CodeType max(CodeType tile) {
            return reduceWholeTile(tile);
        }

        public static CodeType min(CodeType tile) {
            return reduceWholeTile(tile);
        }

        public static CodeType max(CodeType tile, CodeType index, CodeType keepsDim) {
            return reduceCodeType(tile, index, keepsDim, "max");
        }

        public static CodeType min(CodeType tile, CodeType index, CodeType keepsDim) {
            return reduceCodeType(tile, index, keepsDim, "min");
        }

        public static CodeType maximum(CodeType typeA, CodeType typeB) {
            if (typeA instanceof TileType ttA && typeB instanceof TileType ttB) {
                return checkTileTypes(ttA, ttB);
            } else {
                throw new IllegalStateException("Maximum tile operation must be performed over two input tiles");
            }
        }

        public static CodeType minimum(CodeType typeA, CodeType typeB) {
            return switch (typeA) {
                case TileType ttA when typeB instanceof TileType ttB -> checkTileTypes(ttA, ttB);
                case ConstantType c1 when typeB instanceof ConstantType c2 && c1.equals(c2) -> c1.codeType();
                case PrimitiveType p1 when typeB instanceof ConstantType c2 && c2.codeType().equals(p1) -> p1;
                case ConstantType c1 when typeB instanceof PrimitiveType p2 && c1.codeType().equals(p2) -> p2;
                case null, default ->
                        throw new IllegalStateException("minimum tile operation must be performed over two input tiles, but found: " + typeA + " and " + typeB);
            };
        }

        public static CodeType exp(CodeType tile) {
            return unary(tile, "exp");
        }

        public static CodeType exp(CodeType tile, CodeType roundingMode) {
            return checkTileFloat(unary(tile, "exp"));
        }

        public static CodeType exp2(CodeType tile) {
            return unary(tile, "exp2");
        }

        public static CodeType sqrt(CodeType tile) {
            return unary(tile, "sqrt");
        }

        public static CodeType sqrt(CodeType tile, CodeType roundingMode) {
            return checkTileFloat(unary(tile, "sqrt"));
        }

        public static CodeType rsqrt(CodeType tile) {
            return unary(tile, "rsqrt");
        }

        public static CodeType log(CodeType tile) {
            return unary(tile, "log");
        }

        public static CodeType log2(CodeType tile) {
            return unary(tile, "log2");
        }

        public static CodeType truediv(CodeType t1, CodeType t2) {
            return binary(inferConstantType(t1), inferConstantType(t2));
        }

        public static CodeType truediv(CodeType t1, CodeType t2, CodeType rounding) {
            return checkTileFloat(binary(inferConstantType(t1), inferConstantType(t2)));
        }

        public static CodeType where(CodeType condition, CodeType tA, CodeType tB) {
            if (condition instanceof TileType(CodeType dTypeCond, List<Integer> shapeCond)
                    && tA instanceof TileType(CodeType dTypeA, List<Integer> shapeA)
                    && tB instanceof TileType(CodeType dTypeB, List<Integer> shapeB)) {
                // We need to check dTypes and shapes are correct
                if (dTypeA.equals(dTypeB)
                        && dTypeCond.equals(DType.BOOLEAN)
                        && shapeA.equals(shapeB)
                        && shapeA.equals(shapeCond)) {
                    return new TileType(dTypeA, shapeA);
                } else {
                    // TODO: We might relax this condition in the future/
                    throw new IllegalStateException("Where operation needs shapes and dtype to be the same for all operands");
                }
            } else {
                throw new IllegalStateException("Where operation needs 3 input tiles to represent condition, and tile A and B");
            }
        }

        static boolean isMMADimensionCompatible(List<Integer> dimA, List<Integer> dimB, List<Integer> dimC) {
            return dimA.size() == 2 && dimA.size() == dimB.size() && dimA.size() == dimC.size();
        }

        static boolean isMMAShapeCompatible(List<Integer> dimA, List<Integer> dimB, List<Integer> dimC) {
            return dimC.getFirst().equals(dimA.getFirst()) && dimC.get(1).equals(dimB.get(1)) && dimA.get(1).equals(dimB.get(0));
        }

        static TileType checkTileTypes(TileType t1, TileType t2) {
            List<Integer> dimensions = checkTensorShape(t1, t2);
            CodeType elementType = checkScalarTypes(t1.dType(), t2.dType());
            return new TileType(elementType, dimensions);
        }

        static List<Integer> checkTensorShape(TileType t1, TileType t2) {
            if (t1.shape().size() != t2.shape().size()) {
                throw new IllegalStateException("Shapes must have the same length");
            }

            List<Integer> dimensions = new ArrayList<>();
            for (int i = 0; i < t1.shape().size(); i++) {
                int dimA = t1.shape().get(i);
                int dimB = t2.shape().get(i);

                int dim;
                if (dimA == dimB) {
                    // there is no expansion
                    dim = dimA;
                } else {
                    // expand dimensions
                    if (dimA != 1 && dimB == 1) {
                        dim = dimA;
                    } else if (dimA == 1) {
                        dim = dimB;
                    } else {
                        // shape mismatch
                        throw new IllegalStateException("Shapes must have same size!");
                    }
                }
                dimensions.add(dim);
            }
            return dimensions;
        }

        static public CodeType checkScalarTypes(CodeType t1, CodeType t2) {
            if (t1 instanceof PtrType) {
                if (!t2.equals(DType.FLOAT)) {
                    throw new IllegalArgumentException("t1 must be of type float!");
                }
            } else if (t2 instanceof PtrType) {
                throw new IllegalArgumentException("The pointer must be the first argument");
            } else if (t1 instanceof ConstantType || t2 instanceof ConstantType) {
                return checkScalarTypes(reduceScalarType(t1), reduceScalarType(t2));
            } else if (t1 instanceof PrimitiveType && t2 instanceof ClassType classType) {
                // check for type equivalence
                if (classType.equals(ClassType.J_L_FLOAT) && t1.equals(DType.FLOAT)) {
                    return t1;
                } else {
                    throw new IllegalArgumentException("t1 vs t2 vs classType! " + t1 + " vs " + t2);
                }
            } else if (!t1.equals(t2)) {
                throw new IllegalArgumentException("t1 and t2 must be equal, but found `" + t1 + "` vs `" + t2 + "`");
            }
            return t1;
        }

        static CodeType reduceScalarType(CodeType codeType) {
            return codeType instanceof ConstantType constantType ? constantType.codeType() : codeType;
        }

        static CodeType reduce(CodeType tensor, ConstantType axis) {
            if (!axis.codeType().equals(DType.INT)) {
                throw new IllegalArgumentException("Axis must be of type int!");
            }
            // obtain the axis to perform the reduction
            int axisValue = (int) axis.value();
            if (axisValue < 0 || axisValue > 2) {
                throw new IllegalArgumentException("axis must be a positive integer between 0 and 2!");
            }

            if (tensor instanceof TileType tensorType) {
                List<Integer> reduceShape = new ArrayList<>();
                for (int i = 0; i < tensorType.rank(); i++) {
                    reduceShape.add(i == axisValue ? 1 : tensorType.shape().get(i));
                }
                return new TileType(tensorType.dType(), reduceShape);
            }
            throw new IllegalArgumentException("tile must be of type TileType!");
        }

        static CodeType reduce(CodeType tensor, boolean keepDims, List<CodeType> axisValues) {
            for (CodeType ct : axisValues) {
                if (!(ct instanceof  ConstantType constant && constant.codeType().equals(DType.INT))) {
                    throw new IllegalArgumentException("Axis must be of type int");
                }
            }

            Set<Integer> reducesAxes = new HashSet<>();
            for (CodeType ct : axisValues) {
                ConstantType constant = (ConstantType) ct;
                reducesAxes.add((Integer) constant.value());
            }

            // obtain the axis to perform the reduction
            if (tensor instanceof TileType tileType) {
                List<Integer> reduceShape = new ArrayList<>();
                for (int i = 0; i < tileType.rank(); i++) {
                    if (!reducesAxes.isEmpty() && !reducesAxes.contains(i)) {
                        reduceShape.add(tileType.shape().get(i));
                    } else if (keepDims) {
                        // if it is present and keepDim is enabled, then we add one
                        reduceShape.add(1);
                    }
                    // otherwise, we don't add the shape
                }
                return new TileType(tileType.dType(), reduceShape);
            }
            throw new IllegalArgumentException("tile must be of type TileType!");
        }

        static CodeType inferConstantType(CodeType codeType) {
            if (codeType instanceof ConstantType constantType) {
                if (constantType.value() instanceof TileType || constantType.value() instanceof ShapeType) {
                    return (CodeType) constantType.value();
                }
                return codeType;
            }
            return codeType;
        }

        static List<Integer> transposeShape(List<Integer> inputShape) {
            if (inputShape.size() < 2) {
                throw new IllegalArgumentException("tensor shape must be at least of 2D for a transpose operation");
            }
            List<Integer> transposeShape = new ArrayList<>();
            transposeShape.add(inputShape.get(1));
            transposeShape.add(inputShape.get(0));
            for (int i = 2; i < inputShape.size(); i++) {
                transposeShape.add(inputShape.get(i));
            }
            return transposeShape;
        }

        static ShapeType inferReshapeDims(CodeType reshapeDims) {
            if (reshapeDims instanceof ShapeType shapeDims) {
                return shapeDims;
            } else if (reshapeDims instanceof ConstantType constantType && constantType.value() instanceof ShapeType ct) {
                return ct;
            }
            throw new IllegalStateException("Input CodeType not recognized: " + reshapeDims.getClass());
        }

        static DimType inferDims(CodeType reshapeDims) {
            if (reshapeDims instanceof DimType shapeDims) {
                return shapeDims;
            } else if (reshapeDims instanceof ConstantType constantType && constantType.value() instanceof DimType ct) {
                return ct;
            }
            throw new IllegalStateException("Input CodeType not recognized: " + reshapeDims.getClass());
        }

        private static void check(int bufferDims, int shapeDim, String op) {
            if (bufferDims != shapeDim) {
                throw new IllegalArgumentException("Shape dimensions between the memory buffer and shape do not match in the " + op + " operation: " + bufferDims + " vs " + shapeDim);
            }
        }

        private static PtrType inferPtrType(CodeType codeType) {
            if (codeType instanceof TileType tt && tt.dType() instanceof PtrType ptrType) {
                return ptrType;
            } else {
                throw new IllegalStateException("Input ptr must be of type TileType<PtrType>");
            }
        }

        private static CodeType tileConstructValidation(CodeType shape) {
            if (shape instanceof ShapeType(List<Integer> shapes)) {
                return new TileType(DType.FLOAT, shapes);
            }
            throw new IllegalArgumentException("Tile operation, first argument expected to be of type ShapeType but found : " + shape.getClass());
        }

        private static CodeType tileConstructValidation(CodeType shape, CodeType dType) {
            if (shape instanceof ShapeType(List<Integer> shapes) && dType instanceof ConstantType ct && ct.value() instanceof CodeType codeType) {
                return new TileType(codeType, shapes);
            }
            throw new IllegalArgumentException("Tile operation, first argument expected to be of type ShapeType but found : " + shape.getClass());
        }

        private static List<Integer> broadcastShapes(List<List<Integer>> shapes) {
            int max = 0;
            for (List<Integer> shape: shapes) {
                max = Math.max(max, shape.size());
            }
            List<Integer> resultShape = new ArrayList<>(Collections.nCopies(max, 1));
            for (List<Integer> shape: shapes) {
                // we propagate the shape right to left
                for (int i = shape.size() - 1; i >= 0; i--) {
                    int valueToInspect = shape.get(i);
                    int indexResult = max - shape.size() + i;
                    int resultTemp = resultShape.get(indexResult);
                    if (valueToInspect == resultTemp || valueToInspect == 1) {
                        continue;
                    }
                    if (resultTemp == 1) {
                        resultShape.set(indexResult, valueToInspect);
                    } else {
                        throw new IllegalStateException("index shapes not compatible for the broadcast operation");
                    }
                }
            }
            return resultShape;
        }

        private static CodeType getCodeType(Object value) {
            if (value.equals(DType.FLOAT16)) {
                return DType.FLOAT16;
            } else if (value.equals(DType.FLOAT)) {
                return DType.FLOAT;
            } else if (value.equals(DType.DOUBLE)) {
                return DType.DOUBLE;
            } else if (value.equals(DType.SHORT)) {
                return DType.SHORT;
            } else if (value.equals(DType.INT)) {
                return DType.INT;
            } else if (value.equals(DType.BOOLEAN)) {
                return DType.BOOLEAN;
            } else {
                throw new UnsupportedOperationException("DTupe not supported");
            }
        }

        private static CodeType checkTileShapeComparisonOperation(CodeType a, CodeType b) {
            if (a instanceof TileType tt && !(b instanceof TileType)) {
                return new TileType(DType.BOOLEAN, tt.shape());
            } else if (!(a instanceof TileType) && b instanceof TileType tt2) {
                return new TileType(DType.BOOLEAN, tt2.shape());
            } else if (a instanceof TileType tt1 && b instanceof TileType tt2) {
                // Are shapes compatible?
                if (tt1.shape().size() != tt2.shape().size()) {
                    throw new IllegalStateException("Shapes for the bitwise operations are not compatible");
                }
                for (int i = 0; i < tt1.shape().size(); i++) {
                    if (!Objects.equals(tt1.shape().get(i), tt2.shape().get(i))) {
                        throw new IllegalStateException("Shapes for the bitwise operations are not compatible");
                    }
                }
                return new TileType(DType.BOOLEAN, tt1.shape());
            }
            throw new IllegalStateException("[error] bitwise type not supported");
        }

        private static boolean isTileIndicesValid(CodeType codeType) {
            return ((codeType instanceof ConstantType ct && ct.codeType().equals(JavaType.INT))
                    || (codeType instanceof PrimitiveType pt && pt.equals(JavaType.INT))
                    || (codeType instanceof TileType tileType && tileType.dType().equals(DType.INT)));
        }

        private static boolean isValidIndex(CodeType codeType) {
            return (codeType instanceof PrimitiveType || codeType instanceof ConstantType);
        }

        private static CodeType reduceCodeType(CodeType tile, CodeType index, CodeType keepsDim, String name) {
            if (tile instanceof TileType tileType) {
                boolean keepsDimValue;
                if (keepsDim instanceof ConstantType constantType && constantType.codeType() instanceof PrimitiveType pt && pt.equals(PrimitiveType.BOOLEAN)) {
                    keepsDimValue = (boolean) constantType.value();
                } else {
                    throw new IllegalStateException("keepDims must be a constant for the " + name + " operation");
                }
                if (index instanceof AxesType(List<CodeType> axes)) {
                    return reduce(tile, keepsDimValue, axes);
                } else if (index instanceof ConstantType ct) {
                    int value = (int) ct.value();
                    if (value < 0 || value >= tileType.rank()) {
                        throw new IllegalStateException("Axes is not within the rank of the input tensor for the  " + name + " operation");
                    }
                    return reduce(tile, keepsDimValue, List.of(ct));
                } else {
                    throw new IllegalStateException("Expected an AxesType for the  " + name + " reduction");
                }
            } else {
                throw new IllegalStateException(name + ": first parameters must be a tile");
            }
        }

        private static CodeType reduceWholeTile(CodeType tile) {
            if (tile instanceof TileType tt) {
                // reduce the whole tile
                return new TileType(tt.dType(), List.of(1));
            } else {
                throw new IllegalStateException("First parameters must be a tile");
            }
        }

        private static CodeType unary(CodeType tile, String operation) {
            if (tile instanceof TileType(CodeType dType, List<Integer> shape)) {
                return new TileType(dType, shape);
            } else {
                throw new IllegalStateException( operation + " operation expects a tile as first argument");
            }
        }

        private static CodeType checkTileFloat(CodeType type) {
            if (type instanceof TileType tt) {
                if (!tt.dType().equals(DType.FLOAT) || tt.dType().equals(DType.FLOAT16) || tt.dType().equals(DType.DOUBLE)) {
                    throw new IllegalStateException("[Error] Rounding Mode is only applicable to float type values.");
                }
            }
            return type;
        }

        // TODO: We keep this check in the interpreter, but this could be considered a restriction in the Backend.
        // If so, in the near future we will do the check in the backend code rather than the interpreter.
        private static CodeType checkTileFloat(CodeType type, CodeType roundingMode) {
            CodeType t = checkTileFloat(type);
            if (roundingMode instanceof ConstantType c && c.value() instanceof RoundingMode r) {
                if (r.equals(RoundingMode.APPROX)) {
                    throw new IllegalStateException("Approx rounding mode is not supported for the arithmetic tile operation (add, sub and mul)");
                }
                // It might be other rounding modes that are not supported from the Tile programming model
            }
            return t;
        }
    }
}

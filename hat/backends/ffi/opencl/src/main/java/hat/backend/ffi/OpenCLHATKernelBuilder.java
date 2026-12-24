/*
 * Copyright (c) 2024-2026, Oracle and/or its affiliates. All rights reserved.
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
package hat.backend.ffi;

import hat.buffer.F16Array;
import hat.callgraph.KernelCallGraph;
import hat.codebuilders.C99HATKernelBuilder;
import hat.codetypes.TileType;
import hat.dialect.ArithMathOps;
import hat.dialect.BinaryOpEnum;
import hat.dialect.TileOps;
import hat.phases.HATPhaseUtils;
import hat.types.F16;
import jdk.incubator.code.Value;
import jdk.incubator.code.dialect.core.CoreOp;
import jdk.incubator.code.dialect.core.VarType;
import jdk.incubator.code.dialect.java.ClassType;
import jdk.incubator.code.dialect.java.JavaOp;
import jdk.incubator.code.dialect.java.JavaType;
import jdk.incubator.code.dialect.java.PrimitiveType;
import optkl.IfaceValue;
import optkl.OpHelper;
import optkl.codebuilders.ScopedCodeBuilderContext;
import jdk.incubator.code.Op;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Consumer;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import static hat.phases.HATPhaseUtils.isMathLib;
import static optkl.IfaceValue.Vector.getVectorShape;

public class OpenCLHATKernelBuilder extends C99HATKernelBuilder<OpenCLHATKernelBuilder> {

    @FunctionalInterface
    private interface CodeGenAction {
        void apply() throws IllegalStateException;
    }

    private final Map<String, CodeGenAction> tensorTypeTable;

    private static final String EXTENSION = "EXTENSION";
    private static final String OPENCL = "OPENCL";
    private static final String ENABLE = "enable";
    private static final String GLOBAL_ID = "get_global_id";
    private static final String LOCAL_ID = "get_local_id";
    private static final String GLOBAL_SIZE = "get_global_size";
    private static final String LOCAL_SIZE = "get_local_size";
    private static final String GROUP_ID = "get_group_id";
    private static final String NUM_GROUPS = "get_num_groups";

    // OpenCL 1.2 maps warp size to 1
    private static final int OPENCL_WARP_SIZE = 1;

    // Mapping between API function names and OpenCL intrinsics for the math operations
    private static final Map<String, String> MATH_FUNCTIONS = new HashMap<>();
    static {
        MATH_FUNCTIONS.put("maxf", "max");
        MATH_FUNCTIONS.put("maxd", "max");
        MATH_FUNCTIONS.put("maxf16", "MAX_HAT");
        MATH_FUNCTIONS.put("minf", "min");
        MATH_FUNCTIONS.put("mind", "min");
        MATH_FUNCTIONS.put("minf16", "MIN_HAT");

        MATH_FUNCTIONS.put("expf", "exp");
        MATH_FUNCTIONS.put("expd", "exp");
        MATH_FUNCTIONS.put("expf16", "half_exp");

        MATH_FUNCTIONS.put("cosf", "cos");
        MATH_FUNCTIONS.put("cosd", "cos");
        MATH_FUNCTIONS.put("sinf", "sin");
        MATH_FUNCTIONS.put("sind", "sin");
        MATH_FUNCTIONS.put("tanf", "tan");
        MATH_FUNCTIONS.put("tand", "tan");

        MATH_FUNCTIONS.put("native_cosf", "native_cos");
        MATH_FUNCTIONS.put("native_sinf", "native_sin");
        MATH_FUNCTIONS.put("native_tanf", "native_tan");
        MATH_FUNCTIONS.put("native_expf", "native_exp");

        MATH_FUNCTIONS.put("sqrtf", "sqrt");
        MATH_FUNCTIONS.put("sqrtd", "sqrt");
    }

    protected OpenCLHATKernelBuilder(KernelCallGraph kernelCallGraph, ScopedCodeBuilderContext scopedCodeBuilderContext) {
        super(kernelCallGraph, scopedCodeBuilderContext);
        tensorTypeTable = new HashMap<>();
        tensorTypeTable.put("loadF16", this::f16Type);
        tensorTypeTable.put("load", this::f32Type);
        tensorTypeTable.put("loadF32", this::f32Type);
    }

    @Override
    protected OpenCLHATKernelBuilder tileDeviceKernelDeclaration(TileType tensorType) {
        throw new UnsupportedOperationException("Not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder backendHandleFieldLoadOp(JavaOp.FieldAccessOp.FieldLoadOp fieldLoadOp) {
        throw new UnsupportedOperationException("backendHandleFieldLoadOp operation not supported yet");
    }

    @Override
    public OpenCLHATKernelBuilder defines() {
        return self()
                .hashDefine("HAT_OPENCL")
                .hashIfndef("NULL", _ -> hashDefine("NULL", "0"))
                .when(useAtomic(),_->pragma(OPENCL, EXTENSION, "cl_khr_global_int32_base_atomics", ":", ENABLE))
                .when(useAtomic(),_->pragma(OPENCL, EXTENSION, "cl_khr_local_int32_base_atomics", ":", ENABLE))
                .when(useS16Types(), _ -> pragma(OPENCL, EXTENSION, "cl_khr_fp16", ":", ENABLE))
                .hashDefine("HAT_FUNC", _ -> keyword(""))
                .hashDefine("HAT_KERNEL", _ -> keyword("__kernel"))
                .hashDefine("HAT_GLOBAL_MEM", _ -> keyword("__global"))
                .hashDefine("HAT_LOCAL_MEM", _ -> keyword("__local"))

                // General macros
                .when(useVectors() || useS16Types(), _ -> concatMacro())
                .when(useVectors() || useS16Types(), _ -> prefixMacro())

                // Vector macros
                .when(useVectors(), _ -> defineVectorAccessMacro("VECTOR_0",false))
                .when(useVectors(), _ -> defineVectorAccessMacro("VECTOR_1",true))
                .when(useVectors(), _ -> defineMacroVLoadN())
                .when(useVectors(), _ -> defineMacroVStoreN())
                .when(useVectors(), _ -> defineMacroVectorOf(2))
                .when(useVectors(), _ -> defineMacroVectorOf(3))
                .when(useVectors(), _ -> defineMacroVectorOf(4))
                .when(useVectors(), _ -> defineMacroVectorSelectLoad(VSELECT_LOAD))
                .when(useVectors(), _ -> defineMacroVectorSelectStore(VSELECT_STORE))

                // Narrow types macros
                .when(useS16Types(), _ ->defineMacroBF16Of())
                .when(useS16Types(), _ ->defineMacroF162Float(F16_TO_FLOAT_0, false))
                .when(useS16Types(), _ ->defineMacroF162Float(F16_TO_FLOAT_1, true))
                .when(useS16Types(), _ -> defineMacroF16Of())
                .when(useS16Types(), _ ->defineMacroBF162Float(BF16_TO_FLOAT_0, false))
                .when(useS16Types(), _ ->defineMacroBF162Float(BF16_TO_FLOAT_1, true))

                // Thread access macros
                .when(useThreadConstruct("GIX"), _-> hashDefine("HAT_GIX", _ -> paren(_ -> id(GLOBAL_ID).paren(_ -> intConstZero()))))
                .when(useThreadConstruct("GIY"), _-> hashDefine("HAT_GIY", _ -> paren(_ -> id(GLOBAL_ID).paren(_ -> intConstOne()))))
                .when(useThreadConstruct("GIZ"), _-> hashDefine("HAT_GIZ", _ -> paren(_ -> id(GLOBAL_ID).paren(_ -> intConstTwo()))))
                .when(useThreadConstruct("LIX"), _-> hashDefine("HAT_LIX", _ -> paren(_ -> id(LOCAL_ID).paren(_ -> intConstZero()))))
                .when(useThreadConstruct("LIY"), _-> hashDefine("HAT_LIY", _ -> paren(_ -> id(LOCAL_ID).paren(_ -> intConstOne()))))
                .when(useThreadConstruct("LIZ"), _-> hashDefine("HAT_LIZ", _ -> paren(_ -> id(LOCAL_ID).paren(_ -> intConstTwo()))))
                .when(useThreadConstruct("GSX"), _-> hashDefine("HAT_GSX", _ -> paren(_ -> id(GLOBAL_SIZE).paren(_ -> intConstZero()))))
                .when(useThreadConstruct("GSY"), _-> hashDefine("HAT_GSY", _ -> paren(_ -> id(GLOBAL_SIZE).paren(_ -> intConstOne()))))
                .when(useThreadConstruct("GSZ"), _-> hashDefine("HAT_GSZ", _ -> paren(_ -> id(GLOBAL_SIZE).paren(_ -> intConstTwo()))))
                .when(useThreadConstruct("LSX"), _-> hashDefine("HAT_LSX", _ -> paren(_ -> id(LOCAL_SIZE).paren(_ -> intConstZero()))))
                .when(useThreadConstruct("LSY"), _-> hashDefine("HAT_LSY", _ -> paren(_ -> id(LOCAL_SIZE).paren(_ -> intConstOne()))))
                .when(useThreadConstruct("LSZ"), _-> hashDefine("HAT_LSZ", _ -> paren(_ -> id(LOCAL_SIZE).paren(_ -> intConstTwo()))))
                .when(useThreadConstruct("BIX"), _-> hashDefine("HAT_BIX", _ -> paren(_ -> id(GROUP_ID).paren(_ -> intConstZero()))))
                .when(useThreadConstruct("BIY"), _-> hashDefine("HAT_BIY", _ -> paren(_ -> id(GROUP_ID).paren(_ -> intConstOne()))))
                .when(useThreadConstruct("BIZ"), _-> hashDefine("HAT_BIZ", _ -> paren(_ -> id(GROUP_ID).paren(_ -> intConstTwo()))))
                .when(useThreadConstruct("BSX"), _-> hashDefine("HAT_BSX", _ -> paren(_ -> id(NUM_GROUPS).paren(_ -> intConstZero()))))
                .when(useThreadConstruct("BSY"), _-> hashDefine("HAT_BSY", _ -> paren(_ -> id(NUM_GROUPS).paren(_ -> intConstOne()))))
                .when(useThreadConstruct("BSZ"), _-> hashDefine("HAT_BSZ", _ -> paren(_ -> id(NUM_GROUPS).paren(_ -> intConstTwo()))))
                .when(useThreadConstruct("WRS"), _-> hashDefine("HAT_WRS", _ -> paren(_ -> intValue(OPENCL_WARP_SIZE))))

                // Math Functions
                .when(useS16Types(), _->maxMacro("MAX_HAT"))
                .when(useS16Types(), _->minMacro("MIN_HAT"))

                // Barrier
                .when(useBarrier(), _ ->hashDefine("HAT_BARRIER", _ -> id("barrier").oparen().id("CLK_LOCAL_MEM_FENCE").cparen()))

                // S16 transformations macros
                .when(useS16Types(), _ -> hashDefine("BFLOAT16", _ -> keyword("ushort")))
                .when(useS16Types(), _ -> typedefSingleValueStruct("F16",  "half"))
                .when(useS16Types(), _ -> typedefSingleValueStruct("BF16",  "BFLOAT16"))
                .when(useS16Types(), _ -> unionBfloat16())
                .when(useS16Types(), _ -> build_builtin_bfloat16ToFloat("bf16"))
                .when(useS16Types(), _ -> build_builtin_float2bfloat16("f"))

                // Tensor Macros
                .when(useTensors(), _ -> defineMacroCond(MACRO_COND))
                .when(useTensors(), _ -> defineFragmentCreate(MACRO_FRAGMENT_CREATE))
                .when(useTensors(), _ -> defineMacroTensorFill(MACRO_FRAGMENT_FILL))
                .when(useTensors(), _ -> defineMacroTensorMMA(MACRO_FRAGMENT_MMA))
                .when(useTensors(), _ -> defineMacroTensorLoad(MACRO_FRAGMENT_LOAD_F16))
                .when(useTensors(), _ -> defineMacroTensorStore(MACRO_FRAGMENT_STORE));
    }

    @Override
    public OpenCLHATKernelBuilder atomicInc( Op.Result instanceResult, String name) {
        return id("atomic_inc").paren(_ -> ampersand().recurse( instanceResult.op()).rarrow().id(name));
    }

    private OpenCLHATKernelBuilder defineMacroVectors(String macroName, List<String> params, String construct, Consumer<C99HATKernelBuilder> codeBuilder) {
        return macroNoParenthesis(macroName, params, _ -> id(CONCAT)
                .paren(_ -> id(construct).comma().id(N))
                .paren( _ -> {
                        codeBuilder.accept(self());
                        intConstZero().comma().sp().id(CONCAT)
                        .paren(_ -> id(VECTOR).comma().id(IS_LOCAL))
                        .paren( _ -> id(ADDDR).comma().id(INDEX));
                }));
    }

    /**
     * <code>
     *     #define VLOADN(N, addr, index, isLocal) CONCAT(vload, N)(0, CONCAT(VECTOR_, isLocal)(addr, index))
     * </code>
     *
     * @return {@link OpenCLHATKernelBuilder}
     */
    private OpenCLHATKernelBuilder defineMacroVLoadN() {
        return defineMacroVectors(VLOADN, getMacroVectorParamsLoad(), VLOAD,  _ -> self());
    }

    /**
     * <code>
     *     #define VSTOREN(N, addr, index, isLocal, vectorVal) CONCAT(vstore, N)((vectorVal), 0, CONCAT(VECTOR_, isLocal)(addr, index))
     * </code>
     *
     * @return {@link OpenCLHATKernelBuilder}
     */
    private OpenCLHATKernelBuilder defineMacroVStoreN() {
        return defineMacroVectors(VSTOREN, getMacroVectorParamsStore(), VSTORE,  _ ->  id(VECTOR_VAL).comma().sp());
    }

    /**
     * <code>
     *     #define VECTOR_OF4(elementType, p0, p1, p2, p3) (CONCAT(elementType,4))(p0,p1,p2,p3)
     * </code>
     *
     * @param lanes
     *  vector width
     * @return {@link OpenCLHATKernelBuilder}
     */
    private OpenCLHATKernelBuilder defineMacroVectorOf(int lanes) {
        List<String> params = new ArrayList<>();
        params.add(ELEMENT_TYPE);
        IntStream.range(0, lanes).mapToObj(i -> "p" + i).forEach(params::add);
        return macroNoParenthesis(VECTOR_OF + lanes, params, _ -> {
            paren(_ -> id(CONCAT).paren(_ -> id(ELEMENT_TYPE).comma().id(String.valueOf(lanes))));
            paren(_ -> {
                for (int i = 1; i < params.size(); i++) {
                    id(params.get(i));
                    either((i < params.size() - 1), _ -> comma(), _ -> self());
                }
            });
        });
    }

    /**
     * <code>
     * #define F16_OF(val) (F16_t){(val)}
     * </code>
     *
     * @return {@link OpenCLHATKernelBuilder}
     */
    private OpenCLHATKernelBuilder defineMacroF16Of() {
        List<String> params = List.of("val");
        return macroNoParenthesis(C99HATKernelBuilder.F16_OF, params, _ ->
                paren(_ -> f16Type())
                        .brace(_ ->
                                paren(_-> id("val"))));
    }

    /**
     * <code>
     *  #define BF16_OF(val) (BF16_t){floatTobfloat16(val)}
     * </code>
     *
     * @return {@link OpenCLHATKernelBuilder}
     */
    private OpenCLHATKernelBuilder defineMacroBF16Of() {
        List<String> params = List.of("val");
        return macroNoParenthesis(C99HATKernelBuilder.BF16_OF, params, _ ->
                paren(_ -> bf16Type())
                        .brace(_ -> builtin_float2bfloat16().paren(_-> id("val"))));
    }

    /**
     * <code>
     *     #define F16_TO_FLOAT_0(val) (float)(val->value)
     *     #define F16_TO_FLOAT_1(val) (float)(val.value)
     * </code>
     *
     * @param name
     *       Name of the OpenCL Macro
     * @param isLocal
     *       Flag to indicate if access is from a local/private region or global region.
     * @return {@link OpenCLHATKernelBuilder}
     */
    private OpenCLHATKernelBuilder defineMacroF162Float(String name, boolean isLocal) {
        List<String> params = List.of("val");
        return macroNoParenthesis(name, params, _ ->
                paren(_ -> f32Type())
                        .paren(_-> id("val")
                                .dotOrArrow(isLocal)
                                .id(VALUE)));
    }

    /**
     * <code>
     *     #define BF16_TO_FLOAT_0(val) (bfloat16Tofloat(val->value))
     *     #define BF16_TO_FLOAT_1(val) (bfloat16Tofloat(val.value))
     * </code>
     * @param name
     *     Name of the OpenCL Macro
     * @param isLocal
     *     Flag to indicate if access is from a local/private region or global region.
     * @return {@link OpenCLHATKernelBuilder}
     */
    private OpenCLHATKernelBuilder defineMacroBF162Float(String name, boolean isLocal) {
        List<String> params = List.of("val");
        return macroNoParenthesis(name, params, _ ->
                paren(_ -> builtin_bfloat16ToFloat()
                        .paren(_-> id("val")
                                .dotOrArrow(isLocal)
                                .id(VALUE))));
    }

    private OpenCLHATKernelBuilder forLoop(String i, String from, String to) {
        return forKeyword().sp().paren(_ -> {
            s32Type().sp().id(i).assign().id(from).semicolon();
            id(i).sp().lt().sp().id(to).semicolon();
            id(i).plusplus();
        });
    }

    /**
     * <code>
     *  #define MACRO_COND(row, col, condition) ((condition) ? (col) : (row))
     * </code>
     *
     * @param macroName
     *
     * @return {@link OpenCLHATKernelBuilder}
     */
    private OpenCLHATKernelBuilder defineMacroCond(String macroName) {
        List<String> macroCondAssignParams = List.of("row", "col", "condition");
        return macroNoParenthesis(macroName, macroCondAssignParams, _ ->
                paren(_ -> parenId("condition").sp().questionMark().sp().parenId("col").sp().colon().sp().parenId("row"))).nl();
    }

    /**
     * List of macros using __VA_ARGS__:
     *
     * <p>
     * <code>
     * #define FRAGMENT_CREATE_3(type, name, size) type name[size]
     * #define FRAGMENT_CREATE_7(kind, size, m, n, k, type, name) nvcuda::wmma::fragment<nvcuda::wmma::kind, m, n, k, type> name
     * #define FRAGMENT_CREATE_8(kind, size, m, n, k, type, layout, name) nvcuda::wmma::fragment<nvcuda::wmma::kind, m, n, k, type, layout> name
     * #define FRAGMENT_CREATE_SELECT(_1, _2, _3, _4, _5, _6, _7, _8, NAME, ...) NAME
     * #define FRAGMENT_CREATE(...) FRAGMENT_CREATE_SELECT(__VA_ARGS__,FRAGMENT_CREATE_8,FRAGMENT_CREATE_7,INVALID,INVALID,INVALID,FRAGMENT_CREATE_3)(__VA_ARGS__)
     * </code>
     * </p>
     *
     * @param macroName
     * @return {@link OpenCLHATKernelBuilder}
     */
    private OpenCLHATKernelBuilder defineFragmentCreate(String macroName) {
        List<String> params = List.of("type",  "name", "size");
        macroNoParenthesis(macroName + "_3", params, _ ->
                id(params.getFirst()).sp().id(params.get(1)).sbrace(_ -> id(params.get(2))));

        List<String> params1  = List.of("kind", "size", "m", "n", "k", "type", "name");
        macroNoParenthesis(macroName + "_7", params1, _ ->
                id(params1.get(5)).sp().id(params1.get(6)).sbrace(_ -> id(params1.get(1))));

        List<String> params2 = List.of("kind", "size", "m", "n", "k", "type", "layout", "name");
        macroNoParenthesis(macroName + "_8", params2, _ ->
                id(params2.get(5)).sp().id(params2.get(7)).sbrace(_ -> id(params2.get(1))));

        List<String> params3 = List.of("_1", "_2", "_3", "_4", "_5", "_6", "_7", "_8", "NAME", "...");
        macroNoParenthesis("FRAGMENT_CREATE_SELECT", params3, _ ->
                id("NAME"));

        List<String> params4 = List.of("...");
        macroNoParenthesis("FRAGMENT_CREATE", params4, _ ->
                id("FRAGMENT_CREATE_SELECT").paren(_ ->
                        id("__VA_ARGS__").comma()
                                .id("FRAGMENT_CREATE_8").comma()
                                .id("FRAGMENT_CREATE_7").comma()
                                .id("INVALID").comma()
                                .id("INVALID").comma()
                                .id("INVALID").comma()
                                .id("FRAGMENT_CREATE_3"))
                        .paren( _ -> id("__VA_ARGS__")));
        return self();
    }

    /**
     * Code example being generated:
     *
     * <p>
     *     <code>
     *       for (int m = 0; m < SHAPE_1; m++)
     *           for (int n = 0; n < SHAPE_2; n++)
     *             tensor[m * SHAPE_2 + n] = initValue;
     *     </code>
     * </p>
     *
     * @param name
     *     Macro name
     *
     * @return {@link OpenCLHATKernelBuilder}
     */
    private OpenCLHATKernelBuilder defineMacroTensorFill(String name) {
        List<String> params = paramsOfTensorFillMacro();
        hashDefineKeyword().sp().id(name).paren( _ -> commaSpaceSeparated(params, this::id)).sp().backslash().nl();
        String from = ZERO;
        forLoop(params.get(0), from, params.get(3)).sp().brace(_ -> {
            in().sp().backslash().nl().forLoop(params.get(1), from, params.get(4)).sp().in();
            brace(_ -> sp().backslash().nl()
                    .id(ARRAY)
                    .sbrace(_ ->
                            id(params.getFirst()).mul()
                                    .id(params.get(4))
                                    .plus()
                                    .id(params.get(1)))
                    .assign().constant(params.get(5))
                    .semicolon().sp().backslash().nl()).out().out();
        });
        sp().backslash().nl();
        return self();
    }

    /**
     * Example of code being generated:
     *
     * <p>
     * <code>
     *  for (int m = 0; m < WMMA_M; m++) {
     *    for (int n = 0; n < WMMA_N; n++) {
     *       float sum = acc[m][n];
     *       for (int k = 0; k < WMMA_K; k++) {
     *         F16_t ha = a_frag[m * WMMA_K + k];
     *         F16_t hb = b_frag[k * WMMA_N + n];
     *         F16_t result = (F16_t){(ha.value * hb.value)};
     *         sum += (float)(result.value);
     *       }
     *       acc[m][n] = sum;
     *    }
     * }
     * </code>
     * </p>
     *
     */
    private OpenCLHATKernelBuilder defineMacroTensorMMA(String name) {
        // params: i, j, k, acc, tensorA, tensorB, tensorC, tensorResult, M, N, K
        List<String> params = paramsOfTensorMMAMacro();
        nl().hashDefineKeyword().sp().id(name).paren( _ -> commaSpaceSeparated(params, this::id)).sp().backslash().nl();
        String from = ZERO;

        String varA = params.get(0);
        String varB = params.get(1);
        String varC = params.get(2);
        String acc = params.get(3);
        String tensorA = params.get(4);
        String tensorB = params.get(5);
        String tensorC = params.get(6);
        String result = params.get(7);
        String M = params.get(8);
        String N = params.get(9);
        String K = params.get(10);

        forLoop(varA, from, M).sp().brace(_ -> {
            in().sp().backslash().nl().forLoop(varB, from, N).in();
            brace(_ -> {
                sp().backslash().nl().f32Type().sp().id(acc).assign().id(tensorC).sbrace(_ ->
                        id(varA).mul().id(N).sp().plus().id(varB)).semicolon().sp().backslash().nl();
                forLoop(varC, from, K).sp().in();
                brace(_ -> {
                    sp().backslash().nl();
                    String ha = generateVariableName("ha_");
                    String hb = generateVariableName("hb_");
                    String resultTensor = generateVariableName("h_res_");
                    f16Type().sp().id(ha).assign().id(tensorA).sbrace(_ -> id(varA).mul().id(K).sp().plus().id(varC)).semicolon().sp().backslash().nl();
                    f16Type().sp().id(hb).assign().id(tensorB).sbrace(_ -> id(varC).mul().id(N).sp().plus().id(varB)).semicolon().sp().backslash().nl();
                    f16Type().sp().id(resultTensor).assign().paren(_ -> f16Type()).brace(_ -> paren(_ -> id(ha).dot().id(VALUE).mul().id(hb).dot().id(VALUE))).semicolon().sp().backslash().nl();
                    id(acc).sp().plusEquals().cast(_ -> f32Type()).paren(_ -> id(resultTensor).dot().id(VALUE)).semicolon().sp().backslash().nl();
                }).sp().backslash().nl().out();
                id(result).sbrace(_ -> id(varA).sp().mul().sp().id(N).sp().plus().sp().id(varB)).assign().id(acc).semicolon().sp().backslash().nl();
            }).sp().backslash().nl().out();
        }).out();
        sp().backslash().nl().nl();
        return self();
    }

    public OpenCLHATKernelBuilder parenId(String id) {
        return paren(_ -> id(id));
    }

    public OpenCLHATKernelBuilder defineMacroTensorLoad(String macroName) {
        List<String> params = paramsOfTensorLoad();
        final int from = 0;
        return macroNoParenthesis(macroName, params, _ -> {
            sp().backslash().nl();
            forLoop("varA", Integer.toString(from), "M").sp().in();
            String row = generateVariableName("row_");
            brace(_ -> {
                sp().backslash().nl().s32Type().sp().id(row).assign();
                id("iIndexValue").plus().id("varA").semicolon().sp().backslash().nl();
                forLoop("varB", String.valueOf(from), N).sp().in();
                String col = generateVariableName("col_");
                brace(_ -> {
                    sp().backslash().nl().s32Type().sp().id(col).assign().id("jIndexValue").plus().id("varB").semicolon().sp().backslash().nl();
                    String index = generateVariableName(INDEX_PREFIX);
                    s32Type().sp().id(index).assign();

                    id(MACRO_COND).paren(_ -> id(row).comma().id(col).comma().id("isColumnMajor")).sp().mul().sp();
                    id("leadingDimension").sp().plus().id(MACRO_COND).paren(_ -> id(col).comma().id(row).comma().id("isColumnMajor")).semicolon().sp().backslash().nl();

                    String ha = generateVariableName("ha_");

                    // TODO: We assume a load from global memory. In future version, we will process loads from other memory regions of the accelerator
                    HAT_GLOBAL_MEM().sp().suffix_t(F16Array.F16Impl.class).asterisk().sp().id(ha).assign().ampersand();

                    id("reference").rarrow().id(ARRAY).sbrace( _ -> id(index)).semicolon().sp().backslash().nl();
                    String r = generateVariableName("r_");
                    f16Type().sp().id(r).assign().cast( _ -> f16Type()).brace( _-> id(ha).rarrow().id(VALUE)).semicolon().sp().backslash().nl();

                    // store into the accumulator
                    emitText("tensorToLoad").sbrace( _ -> id("varA").sp().mul().id(N).sp().plus().id("varB"));
                    equals().sp().id(r).semicolon().sp().backslash().nl();
                }).out().sp().backslash().nl();
            }).out().sp().backslash().nl();
        });
    }

    /**
     * Code example being generated:
     *
     * <p>
     * <code>
     *  for (int m = 0; m < WMMA_M; m++) {
     *  int rowC = cRow + m;
     *   for (int n = 0; n < WMMA_N; n++) {
     *      int colC = cCol + n;
     *      int idxC = (cRow) + (cCol) * ldc;
     *      matrixC->array[idxC] = acc[m * 16 + n];
     *   }
     * }
     * </code>
     * </p>
     */
    public OpenCLHATKernelBuilder defineMacroTensorStore(String macroName) {
        List<String> params = List.of("M", "N", "varA", "varB", "iIndexValue", "jIndexValue", "isColumnMajor", "leadingDimension", "reference", "tensorToStore", "memAccessLayout");
        return macroNoParenthesis(macroName, params, _ -> {
            backslash().nl();
            final int from = 0;
            forLoop("varA", String.valueOf(from), "M").in();
            String row = generateVariableName("row_");
            brace(_ -> {
                sp().backslash().nl().s32Type().sp().id(row).assign();
                id("iIndexValue").plus().id("varA").semicolon().sp().backslash().nl();
                forLoop("varB", String.valueOf(from), "N").sp().in();
                String col = generateVariableName("col_");
                brace(_ -> {
                    sp().backslash().nl().s32Type().sp().id(col).assign();
                    id("jIndexValue").plus().id("varB").semicolon().sp().backslash().nl();
                    String index = generateVariableName(INDEX_PREFIX);
                    s32Type().sp().id(index).assign()
                            //.id("aVal")
                            .id(MACRO_COND).paren(_ -> id(row).comma().id(col).comma().id("isColumnMajor"))
                            .sp().mul().sp().id("leadingDimension").sp().plus()
                            //.id("bVal")
                            .id(MACRO_COND).paren(_ -> id(col).comma().id(row).comma().id("isColumnMajor"))
                            .semicolon().sp().backslash().nl();
                    // TODO: We assume a load from global memory. In future version, we will process loads from other memory regions of the accelerator
                    id("reference").rarrow().id(ARRAY).sbrace( _ -> id(index)).assign();
                    id("tensorToStore").sbrace( _ -> id("varA").mul().id("N").plus().id("varB"));
                    semicolon().sp().backslash().nl();
                }).out().sp().backslash().nl();
            }).out().sp().backslash().nl();
        });
    }

    @Override
    public OpenCLHATKernelBuilder hatBinaryVectorOp(OpHelper.Invoke binOp) {
        return paren(_-> {
            recurseResultOrThrow(binOp.op().operands().get(0));
            sp().id(BinaryOpEnum.of(binOp.op()).symbol()).sp();
            recurseResultOrThrow(binOp.op().operands().get(1));
        });
    }

    @Override
    protected String mapMathIntrinsic(String hatMathIntrinsicName) {
        return MATH_FUNCTIONS.getOrDefault(hatMathIntrinsicName, hatMathIntrinsicName);
    }

    @Override
    protected OpenCLHATKernelBuilder varOpForNarrowType(CoreOp.VarOp varOp) {
        // obtain the category:
        Value first = varOp.operands().getFirst();
        Class<?> narrowCategory;
        if (first.declaringElement() instanceof JavaOp.InvokeOp invokeOp) {
            // Find the category - This is the generic case, when ALL custom ops are removed
            Stream<OpHelper.Invoke> stream = OpHelper.Invoke.stream(kernelCallGraph.lookup(), invokeOp);
            Optional<OpHelper.Invoke> invoke = stream.findFirst();
            narrowCategory = HATPhaseUtils.reduceFloatType(invoke);
            if (narrowCategory == null && isMathLib(invoke)) {
                narrowCategory = HATPhaseUtils.reduceFloatTypeFromReturnType(invoke);
            }
        } else {
            throw new IllegalStateException("Expected an invoke, but found: " + first.declaringElement().getClass());
        }
        if (narrowCategory == null) {
            throw new IllegalStateException("Narrow type can't be null: ");
        }
        f16OrBF16(narrowCategory).sp().assign(
                _ -> id(varOp.varName()),
                _ -> recurse(OpHelper.asResultOrThrow(varOp.operands().getFirst()).op()));
        return self();
    }

    @Override
    protected OpenCLHATKernelBuilder varOpForVectors(CoreOp.VarOp varOp) {
        // build VectorType
        VarType resultType = varOp.resultType();
        if (!(resultType.valueType() instanceof PrimitiveType)) {
            IfaceValue.Vector.Shape vectorShape = null;
            if (resultType.valueType() instanceof ClassType classType) {
                vectorShape = getVectorShape(kernelCallGraph.lookup(), classType);
            } else if (resultType.valueType() instanceof VarType varType) {
                vectorShape = getVectorShape(kernelCallGraph.lookup(), varType.valueType());
            }
            if (vectorShape == null) {
                // guarantee we don't have a null shape. Otherwise. we can't generate the correct code
                throw new IllegalStateException("Could not find vector shape");
            }
            // Emit
            type(vectorShape.codeType().toString() + vectorShape.lanes());
            sp().varName(varOp).sp().equals().sp();
            recurseResultOrThrow(varOp.operands().getFirst());
        }
        return self();
    }

    @Override
    protected OpenCLHATKernelBuilder varOpInit(CoreOp.VarOp varOp) {
        suffix_t((ClassType) varOp.varValueType()).sp()
                .assign(_ -> id(varOp.varName()),
                        _ -> recurse(OpHelper.asResultOrThrow(varOp.operands().getFirst()).op()));
        return self();
    }

    @Override
    protected OpenCLHATKernelBuilder varOpLocalMemory(CoreOp.VarOp varOp) {
        HAT_LOCAL_MEM().sp();
        return varOpPrivateMemory(varOp);
    }

    @Override
    protected OpenCLHATKernelBuilder varOpPrivateMemory(CoreOp.VarOp varOp) {
        VarType resultType = varOp.resultType();
        if (resultType.valueType() instanceof VarType varType) {
            suffix_t((ClassType) varType.valueType());
        } else if (resultType.valueType() instanceof ClassType classType) {
            suffix_t(classType);
        }
        return sp().varName(varOp);
    }

    @Override
    protected OpenCLHATKernelBuilder varOpTile(CoreOp.VarOp varOp) {
        throw new UnsupportedOperationException("VarOp for Tiles is not supported for the OpenCL backend");
    }

    @Override
    protected OpenCLHATKernelBuilder hatWarpSize() {
        return id("HAT_WRS");
    }

    private OpenCLHATKernelBuilder generateHatTensorCreate(List<Integer> shape, Object klass, String varTensorName, Value v, int ordering) {
        // Shapes are given in M,N,K triplet
        final int sizeToAllocate = switch (ordering) {
            case TENSOR_ORDER_DEFAULT, TENSOR_ORDER_ACC -> shape.get(0) * shape.get(1); // M x N
            case TENSOR_ORDER_A ->  shape.get(0) * shape.get(2);  // M x K
            case TENSOR_ORDER_B ->  shape.get(2) * shape.get(1);  // K x N
            default -> throw new IllegalStateException("Unexpected value: " + ordering);
        };

        id(MACRO_FRAGMENT_CREATE).paren( _ -> {
            switch (klass) {
                case ClassType classType when OpHelper.isAssignable(scopedCodeBuilderContext.lookup(), classType, F16.class) ->
                        f16Type();
                case PrimitiveType primitiveType when primitiveType.equals(PrimitiveType.FLOAT) -> type("float");
                case null, default -> {
                    // When we derive the type for tensors that are not accumulators
                    if (v.declaringElement() instanceof CoreOp.VarOp tensorVarOp) {
                        Value tensorVar = tensorVarOp.result();
                        String loadVariance = findLoadVariance(tensorVar, tensorVarOp);
                        CodeGenAction typeFunction = tensorTypeTable.getOrDefault(loadVariance, null);
                        if (typeFunction == null) {
                            throw new IllegalStateException("Load Type not supported:" + typeFunction);
                        }
                        typeFunction.apply();
                    }
                }
            }
            comma().sp().varName(varTensorName).comma().sp().intValue(sizeToAllocate);
        });
        return self();
    }

    private OpenCLHATKernelBuilder createTensor(OpHelper.Invoke tensorCreateInvoke) {
        Value v = tensorCreateInvoke.op().result().uses().getFirst();
        if (v.declaringElement() instanceof CoreOp.VarOp tensorVarOp) {
            var shapeValue = findShape(tensorVarOp.result(), tensorVarOp.result());
            var varTensorName = tensorVarOp.varName();
            var ordering = getTensorOrder(tensorVarOp.result());
            List<Integer> shape = obtainShapeTensor(shapeValue);
            return generateHatTensorCreate(shape, null, varTensorName, v, ordering);
        } else {
            throw new IllegalStateException("Value not supported");
        }
    }

    private OpenCLHATKernelBuilder createTensorAccumulator(OpHelper.Invoke tensorCreateInvoke) {
        Value v = tensorCreateInvoke.op().result().uses().getFirst();
        Value shapeValue = tensorCreateInvoke.op().operands().getFirst();
        List<Integer> shape = obtainShapeTensor(shapeValue);
        Object klass = null;
        Value classOperand = tensorCreateInvoke.op().operands().getLast();
        if (classOperand.declaringElement() instanceof CoreOp.ConstantOp constantOp) {
            klass = constantOp.value();
        }
        String varTensorName = null;
        if (v.declaringElement() instanceof CoreOp.VarOp tensorVarOp) {
            varTensorName = tensorVarOp.varName();
        }
        return generateHatTensorCreate(shape, klass, varTensorName, v, TENSOR_ORDER_ACC);
    }

    @Override
    public OpenCLHATKernelBuilder hatTensorCreateOperation(OpHelper.Invoke invoke) {
        List<Value> operands = invoke.op().operands();
        if (operands.isEmpty()) {
            return createTensor(invoke);
        } else {
            return createTensorAccumulator(invoke);
        }
    }

    /**
     * Code example being generated:
     *
     * <p>
     * <code>
     *      for (int m = 0; m < WMMA_M; m++) {
     *         int rowA = aRow + m;
     *         for (int n = 0; n < WMMA_N; n++) {
     *           int colA = aCol + n;
     *           int idxA = rowA + colA * lda;
     *           HAT_GLOBAL_MEM F16Impl_t* ha = &matrixA->array[idxA];
     *           F16_t r = (F16_t){ha->value};
     *           tensorA[m * WMMA_M + n] = r;
     *         }
     *     }
     * </code>
     * </p>
     *
     * @param shape
     * @param iIndexValue
     * @param jIndexValue
     * @param isColumnMajor
     * @param leadingDimension
     * @param ptrValue
     * @param tensorVarOp
     *
     */
    private void generateTensorLoadF16(List<Integer> shape, Value iIndexValue, Value jIndexValue, boolean isColumnMajor, Value leadingDimension, Value ptrValue, CoreOp.VarOp tensorVarOp, int tensorOrder) {

        String varA = generateVariableName(INDEX_PREFIX);
        String varB = generateVariableName(INDEX_PREFIX);
        final int from = 0;
        final int M;
        final int N;

        // ---------------------------
        // Shapes:
        // tensor A   with shape: MxK
        // tensor B   with shape: KxN
        // ---------------------------
        String matrixOrder = tensorOrderTable.get(tensorOrder);
        switch (matrixOrder) {
            case TENSOR_MATRIX_A -> {
                M = shape.get(0); // M
                N = shape.get(2); // K
            }
            case TENSOR_MATRIX_B -> {
                M = shape.get(2); // K
                N = shape.get(1); // N
            }
            case null, default -> throw new IllegalStateException("Tensor load matrix order not detected");
        }

        // We need to get if tensorA or tensorB is being loaded

        forLoop(varA, String.valueOf(from), String.valueOf(M)).sp().in();

        String row = generateVariableName("row_");

        brace(_ -> {
            nl().s32Type().sp().id(row).assign();

            recurseResultOrThrow(iIndexValue).plus().id(varA).semicolon().nl();

            forLoop(varB, String.valueOf(from), String.valueOf(N)).sp().in();

            String col = generateVariableName("col_");

            brace(_ -> {
                nl().s32Type().sp().id(col).assign().recurseResultOrThrow(jIndexValue).plus().id(varB).semicolon().nl();

                String index = generateVariableName(INDEX_PREFIX);
                s32Type().sp().id(index).assign();

                String aVal = row;
                String bVal = col;
                if (isColumnMajor) {
                    aVal = col;
                    bVal = row;
                }
                id(aVal).sp().mul().sp();
                recurseResultOrThrow(leadingDimension).sp().plus().id(bVal).semicolon().nl();

                // TODO: We assume a load from global memory. In future version, we will process loads from other memory regions of the accelerator
                String ha = generateVariableName("ha_");
                type((JavaType) tensorVarOp.varValueType()).sp().id(ha).assign().ampersand();
                recurseResultOrThrow(ptrValue).rarrow().id(ARRAY).sbrace( _ -> id(index)).semicolon().nl();
                String r = generateVariableName("r_");
                f16Type().sp().id(r).assign().cast( _ -> f16Type()).brace( _-> id(ha).rarrow().id(VALUE)).semicolon().nl();

                // store into the accumulator
                emitText(tensorVarOp.varName()).sbrace( _ -> id(varA).sp().mul().intValue(N).sp().plus().id(varB));
                equals().sp().id(r).semicolon().nl();
            }).out();
        }).out();
    }

    /**
     * Code example being generated:
     *
     * <p>
     * <code>
     *     for (int m = 0; m < WMMA_M; m++) {
     *          int rowB = bRow + m;
     *          for (int n = 0; n < WMMA_N; n++) {
     *            int colB = bCol + n;
     *            int idxB = rowB + colB * ldb;
     *            HAT_GLOBAL_MEM F16Impl_t* hb = &matrixB->array[idxB];
     *            F16_t r = (F16_t){hb->value};
     *            b_frag[m * WMMA_M + n] = r;
     *          }
     *      }
     * </code>
     * </p>
     *
     * @param tensorLoadInvoke
     *
     * @return {@link OpenCLHATKernelBuilder}
     */
    @Override
    protected OpenCLHATKernelBuilder hatTensorLoad(OpHelper.Invoke tensorLoadInvoke) {
        List<Value> operands = tensorLoadInvoke.op().operands();
        var ptrValue = operands.getFirst();
        var iIndexValue = operands.get(1);
        var jIndexValue = operands.get(2);
        var leadingDimension = operands.get(3);
        CoreOp.VarOp tensorVarOp = findTensorVarOp(tensorLoadInvoke);
        List<Integer> shape;
        if (tensorVarOp != null) {
            shape = obtainShapeTensor(operands.get(4));
        } else {
            throw new IllegalStateException("[Error][CodeGen] Expected to see an instance of tensorVarOp but `null` found");
        }

        // Obtain if tensorA or tensorB is being loaded.
        // This is important to get the loop-bounds correct if matrices are not square
        int tensorOrder = getTensorOrder(tensorVarOp.result());

        boolean isColumnMajor;
        if (tensorLoadInvoke.op().operands().size() == 6) {
            isColumnMajor = isColumnMajor(operands.getLast());
        } else {
            isColumnMajor = false;
        }

        String varA = generateVariableName(INDEX_PREFIX);
        String varB = generateVariableName(INDEX_PREFIX);
        final int M;
        final int N;

        // ---------------------------
        // Shapes:
        // tensor A   with shape: MxK
        // tensor B   with shape: KxN
        // ---------------------------
        String matrixOrder = tensorOrderTable.get(tensorOrder);
        switch (matrixOrder) {
            case TENSOR_MATRIX_A -> {
                M = shape.get(0); // M
                N = shape.get(2); // K
            }
            case TENSOR_MATRIX_B -> {
                M = shape.get(2); // K
                N = shape.get(1); // N
            }
            case null, default -> throw new IllegalStateException("Tensor load matrix order not detected");
        }

        // params:         List<String> params = List.of("M", "N", "varA", "varB", "iIndexValue", "jIndexValue", "isColumnMajor", "leadingDimension", "reference", "tensorToLoad");
        return id(MACRO_FRAGMENT_LOAD_F16).paren(_ ->
                intValue(M).comma().sp()
                        .intValue(N).comma().sp()
                        .id(varA).comma().sp()
                        .id(varB).comma().sp()
                        .recurseResultOrThrow(iIndexValue).comma().sp()
                        .recurseResultOrThrow(jIndexValue).comma().sp()
                        .id(String.valueOf(isColumnMajor)).comma().sp()
                        .recurseResultOrThrow(leadingDimension).comma().sp()
                        .recurseResultOrThrow(ptrValue).comma().sp()
                        .id(tensorVarOp.varName()));
    }

    /**
     * Code example being generated via the {@code MACRO_FRAGMENT_STORE} macro.
     *
     * <p>
     * {@code
     *  for (int m = 0; m < WMMA_M; m++) {
     *  int rowC = cRow + m;
     *   for (int n = 0; n < WMMA_N; n++) {
     *      int colC = cCol + n;
     *      int idxC = (cRow) + (cCol) * ldc;
     *      matrixC->array[idxC] = acc[m * 16 + n];
     *   }
     * }
     * }
     * </p>
     *
     * @param tensorStoreInvoke
     *
     * @return {@link OpenCLHATKernelBuilder}
     */
    @Override
    protected OpenCLHATKernelBuilder hatTensorStore(OpHelper.Invoke tensorStoreInvoke) {
        List<Value> operands = tensorStoreInvoke.op().operands();
        Value reference = operands.getFirst();
        Value iIndex = operands.get(1);
        Value jIndex = operands.get(2);
        Value tensorToStore = operands.get(3);
        Value ldSize = operands.get(4);
        CoreOp.VarOp tensorVarOp = findVarOpOrThrow(tensorToStore);
        var shape = getShapeFromTensorVarOp(tensorVarOp);
        final boolean isColumnMajor;
        if (tensorStoreInvoke.op().operands().size() == 6) {
            isColumnMajor = isColumnMajor(operands.getLast());
        } else {
            isColumnMajor = false;
        }

        // Output is MxN, given the shape in an (M,N,K) triplet
        final int M = shape.get(0);
        final int N = shape.get(1);
        String varA = generateVariableName(INDEX_PREFIX);
        String varB = generateVariableName(INDEX_PREFIX);

        // params:         List<String> params = List.of("M", "N", "varA", "varB", "iIndexValue", "jIndexValue", "isColumnMajor", "leadingDimension", "reference", "tensorToStore", "memAccessLayout");
        return id(MACRO_FRAGMENT_STORE).paren(_ ->
                intValue(M).comma().sp()
                        .intValue(N).comma().sp()
                        .id(varA).comma().sp()
                        .id(varB).comma().sp()
                        .recurseResultOrThrow(iIndex).comma().sp()
                        .recurseResultOrThrow(jIndex).comma().sp()
                        .id(String.valueOf(isColumnMajor)).comma().sp()
                        .recurseResultOrThrow(ldSize).comma().sp()
                        .recurseResultOrThrow(reference).comma().sp()
                        .id(tensorVarOp.varName()).comma().sp()
                        .id(ZERO));
    }

    @Override
    protected OpenCLHATKernelBuilder hatTileAlignOperation(OpHelper.Invoke invoke) {
        throw new UnsupportedOperationException("Align Tile operation not supported yet for the OpenCL backend");
    }

    @Override
    public OpenCLHATKernelBuilder tileConstantOp(ArithMathOps.ConstantOp constantOp) {
        throw new UnsupportedOperationException("ArithMathOps.ConstantOp is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileIdOp(TileOps.TilePidOp tileIdOp) {
        throw new UnsupportedOperationException("Tile ID Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileLoadOp(TileOps.LoadOp tileLoadOp) {
        throw new UnsupportedOperationException("Tile Load Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileAddOp(ArithMathOps.AddOp tileAddOp) {
        throw new UnsupportedOperationException("Tile Add Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileStoreOp(TileOps.StoreOp tileStoreOp) {
        throw new UnsupportedOperationException("Tile Store Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileNumOp(TileOps.TileNumOp tileNumOp) {
        throw new UnsupportedOperationException("Tile Number Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileFullOp(TileOps.TileFullOp tileFullOp) {
        throw new UnsupportedOperationException("Tile Full Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileShapeOp(TileOps.TileShapeOp tileShapeOp) {
        throw new UnsupportedOperationException("Tile Shape Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileSumOp(TileOps.TileSumOp tileSumOp) {
        throw new UnsupportedOperationException("Tile Sum Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileIndexOp(TileOps.TileIndexOp tileIndexOp) {
        throw new UnsupportedOperationException("Tile Index Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileTransposeOp(ArithMathOps.TransposeOp tileTransposeOp) {
        throw new UnsupportedOperationException("Tile Transpose Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileZerosOp(TileOps.TileZerosOp tileZerosOp) {
        throw new UnsupportedOperationException("Tile Zeros Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileMMAOp(ArithMathOps.MMAOp tileMMAOp) {
        throw new UnsupportedOperationException("Tile MMA Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder cDivOp(ArithMathOps.CDivOp cDivOp) {
        throw new UnsupportedOperationException("Division Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder minOp(ArithMathOps.MinimumOp minOp) {
        throw new UnsupportedOperationException("Min Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileIrangeOp(TileOps.TileIrangeOp tileIrangeOp) {
        throw new UnsupportedOperationException("Tile Irange Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder reshapeOp(ArithMathOps.ReshapeOp reshapeOp) {
        throw new  UnsupportedOperationException("Reshape Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder permuteOp(ArithMathOps.PermuteOp permuteOp) {
        throw new UnsupportedOperationException("Permute Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileDimOp(TileOps.TileDimMapOp tileDimOp) {
        throw new UnsupportedOperationException("Tile Dimension Operation is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileArangeOp(TileOps.TileArangeOp tileArangeOp) {
        throw new UnsupportedOperationException("Tile Arange Op is not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileConvOp(TileOps.TileConvOp tileConvOp) {
        throw new UnsupportedOperationException("Tile ConvOp Operation not supported yet.");
    }

    @Override
    public OpenCLHATKernelBuilder tileOnesOp(TileOps.TileOnesOp tileOnesOp) {
        throw new UnsupportedOperationException("Tile OnesOp is not supported yet");
    }

    @Override
    public OpenCLHATKernelBuilder tileGatherOp(TileOps.GatherOp gatherOp) {
        throw new UnsupportedOperationException("Tile Gather is not supported yet");
    }

    @Override
    public OpenCLHATKernelBuilder tileScatterOp(TileOps.ScatterOp scatterOp) {
        throw new UnsupportedOperationException("Tile Scatter is not supported yet");
    }

    @Override
    public OpenCLHATKernelBuilder tileOffsetOp(TileOps.OffsetOp offsetOp) {
        throw new UnsupportedOperationException("Tile OffsetOp not supported yet");
    }

    @Override
    public OpenCLHATKernelBuilder tileIndicesOp(TileOps.TileIndicesOp indicesOp) {
        throw new UnsupportedOperationException("Tile TileIndicesOp not supported yet");
    }

    @Override
    public OpenCLHATKernelBuilder asTypeOp(TileOps.AsTypeOp asTypeOp) {
        throw new UnsupportedOperationException("Tile AsTypeOp not supported yet");
    }

    @Override
    public OpenCLHATKernelBuilder tileNumBlockOp(TileOps.TileNumBlockOp tileNumBlockOp) {
        throw new UnsupportedOperationException("Tile num blocks ops not supported");
    }

    @Override
    public OpenCLHATKernelBuilder lessThanOp(ArithMathOps.LessThanOp lessThanOp) {
        throw new UnsupportedOperationException("Tile LessThanOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder greaterThanOp(ArithMathOps.GreaterThanOp lessThanOp) {
        throw new UnsupportedOperationException("Tile GreaterThanOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder andOp(ArithMathOps.AndOp andOp) {
        throw new UnsupportedOperationException("Tile AndOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder orOp(ArithMathOps.OrOp orOp) {
        throw new UnsupportedOperationException("Tile OrOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder maxOp(ArithMathOps.MaxOp maxOp) {
        throw new UnsupportedOperationException("Tile MaxOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder minOp(ArithMathOps.MinOp minOp) {
        throw new UnsupportedOperationException("Tile MinOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder maximumOp(ArithMathOps.MaximumOp maximumOp) {
        throw new UnsupportedOperationException("Tile MaximumOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder tileAxesOp(TileOps.TileAxesOp tileAxesOp) {
        throw new UnsupportedOperationException("Tile TileAxesOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder expOp(ArithMathOps.ExpOp expOp) {
        throw new UnsupportedOperationException("Tile ExpOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder trueDivOp(ArithMathOps.TrueDivOp trueDivOp) {
        throw new UnsupportedOperationException("Tile TrueDivOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder tileSubOp(ArithMathOps.SubOp subOp) {
        throw new UnsupportedOperationException("Tile SubOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder tileMulOp(ArithMathOps.MulOp mulOp) {
        throw new UnsupportedOperationException("Tile MulOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder exp2Op(ArithMathOps.Exp2Op exp2Op) {
        throw new UnsupportedOperationException("Tile Exp2Op op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder tileWhereOp(TileOps.TileWhereOp whereOp) {
        throw new UnsupportedOperationException("Tile TileWhereOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder sqrtOp(ArithMathOps.SqrtOp sqrtOp) {
        throw new UnsupportedOperationException("Tile SqrtOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder rsqrtOp(ArithMathOps.RsqrtOp rsqrtOp) {
        throw new UnsupportedOperationException("Tile RsqrtOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder logOp(ArithMathOps.LogOp logOp) {
        throw new UnsupportedOperationException("Tile LogOp op not supported");
    }

    @Override
    public OpenCLHATKernelBuilder log2Op(ArithMathOps.Log2Op log2Op) {
        throw new UnsupportedOperationException("Tile Log2Op op not supported");
    }
}

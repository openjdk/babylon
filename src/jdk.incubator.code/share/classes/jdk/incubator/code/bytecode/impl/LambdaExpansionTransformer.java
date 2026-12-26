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
package jdk.incubator.code.bytecode.impl;

import java.lang.constant.ClassDesc;
import java.lang.constant.ConstantDesc;
import java.lang.constant.DirectMethodHandleDesc;
import java.lang.constant.MethodTypeDesc;
import java.lang.invoke.LambdaMetafactory;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.lang.reflect.GenericArrayType;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.lang.reflect.ParameterizedType;
import java.lang.reflect.Type;
import java.lang.reflect.TypeVariable;
import java.lang.reflect.WildcardType;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.SequencedMap;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import jdk.incubator.code.Block;
import jdk.incubator.code.CodeTransformer;
import jdk.incubator.code.CodeType;
import jdk.incubator.code.Op;
import jdk.incubator.code.Quoted;
import jdk.incubator.code.Value;
import jdk.incubator.code.dialect.core.CoreOp;
import jdk.incubator.code.dialect.core.CoreOp.FuncOp;
import jdk.incubator.code.dialect.core.CoreType;
import jdk.incubator.code.dialect.core.FunctionType;
import jdk.incubator.code.dialect.core.VarType;
import jdk.incubator.code.dialect.java.ClassType;
import jdk.incubator.code.dialect.java.FieldRef;
import jdk.incubator.code.dialect.java.JavaOp;
import jdk.incubator.code.dialect.java.JavaType;
import jdk.incubator.code.dialect.java.MethodRef;
import jdk.incubator.code.dialect.java.WildcardType.BoundKind;
import jdk.incubator.code.extern.DialectFactory;
import jdk.incubator.code.internal.OpBuilder;
import jdk.incubator.code.internal.ConstantValueAnalysis;
import jdk.incubator.code.runtime.ReflectableLambdaMetafactory;

import static java.lang.constant.ConstantDescs.*;

/**
 * Lambda expansion transformer generates a module with lambda operations replaced
 * by dynamic function calls and with synthetic functions for lambda bodies and
 * reflectable lambda model builders.
 */
final class LambdaExpansionTransformer implements CodeTransformer {

    private static final DirectMethodHandleDesc DMHD_LAMBDA_METAFACTORY = ofCallsiteBootstrap(
            LambdaMetafactory.class.describeConstable().orElseThrow(),
            "metafactory",
            CD_CallSite, CD_MethodType, CD_MethodHandle, CD_MethodType);

    private static final DirectMethodHandleDesc DMHD_LAMBDA_ALT_METAFACTORY = ofCallsiteBootstrap(
            LambdaMetafactory.class.describeConstable().orElseThrow(),
            "altMetafactory",
            CD_CallSite, CD_Object.arrayType());

    private static final DirectMethodHandleDesc DMHD_REFLECTABLE_LAMBDA_METAFACTORY = ofCallsiteBootstrap(
            ReflectableLambdaMetafactory.class.describeConstable().orElseThrow(),
            "metafactory",
            CD_CallSite, CD_MethodType, CD_MethodHandle, CD_MethodType);

    private static final DirectMethodHandleDesc DMHD_REFLECTABLE_LAMBDA_ALT_METAFACTORY = ofCallsiteBootstrap(
            ReflectableLambdaMetafactory.class.describeConstable().orElseThrow(),
            "altMetafactory",
            CD_CallSite, CD_Object.arrayType());

    private final MethodHandles.Lookup lookup;
    private final Set<String> names;
    private final List<FuncOp> functions = new ArrayList<>();
    private final LinkedHashMap<String, FuncOp> modelsToBuild = new LinkedHashMap<>();
    private int nextLambdaIndex;
    // used for expression constants evaluation only
    private final ConstantValueAnalysis constants = new ConstantValueAnalysis(_ -> List.of());

    private LambdaExpansionTransformer(MethodHandles.Lookup lookup, Set<String> names) {
        this.lookup = lookup;
        this.names = new LinkedHashSet<>(names);
    }

    static <O extends Op & Op.Invokable> CoreOp.ModuleOp transform(MethodHandles.Lookup lookup,
                                                                   SequencedMap<String, ? extends O> ops) {
        return new LambdaExpansionTransformer(lookup, ops.sequencedKeySet()).transform(ops);
    }

    private <O extends Op & Op.Invokable> CoreOp.ModuleOp transform(SequencedMap<String, ? extends O> ops) {
        for (var e : ops.sequencedEntrySet()) {
            functions.add(switch (e.getValue()) {
                case FuncOp fop -> fop.transform(e.getKey(), this);
                case JavaOp.LambdaOp lop -> quotationToImpl(e.getKey(), lambdaToQuotation(lop));
                default -> throw new IllegalArgumentException("Unsupported invokable operation: " + e.getValue());
            });
        }
        if (!modelsToBuild.isEmpty()) {
            CoreOp.ModuleOp module = OpBuilder.createBuilderFunctions(
                    modelsToBuild,
                    b -> b.add(JavaOp.fieldLoad(
                            FieldRef.field(JavaOp.class, "JAVA_DIALECT_FACTORY", DialectFactory.class))));
            names.addAll(module.functionTable().sequencedKeySet());
            for (FuncOp builder : module.functionTable().sequencedValues()) {
                // module may contain chunked large lambdas, which must also be expanded
                functions.add(builder.transform(this));
            }
        }
        return CoreOp.module(functions);
    }

    // constructs lambda quotation function
    private FuncOp lambdaToQuotation(JavaOp.LambdaOp lop) {
        Map<Value, Object> capturedConstants = new HashMap<>();
        lop.capturedValues().stream().forEach(v -> constants.evaluate(v).ifPresent(c -> capturedConstants.put(v, c)));
        // embed captured constants into quotation function
        return Quoted.embedOp(lop, capturedConstants);
    }

    // transforms lambda quotation function to its implemetnation
    private FuncOp quotationToImpl(String name, FuncOp quotation) {
        // @@@ extract or pass the lambda body yield type
        CodeType retType = quotation.elements().filter(JavaOp.LambdaOp.class::isInstance).findFirst()
                .map(e -> ((JavaOp.LambdaOp)e).body().yieldType()).orElseThrow();
        return CoreOp.func(name, CoreType.functionType(retType)).body(b ->
                b.transformBody(quotation.body(),
                                quotation.parameters().stream().map(p -> b.parameter(p.type())).toList(),
                                (block, op) -> {
                                    switch (op) {
                                        case CoreOp.QuotedOp qo when qo.quotedOp() instanceof JavaOp.LambdaOp lambda ->
                                            block.transformBody(lambda.body(),
                                                                lambda.parameters().stream().map(p -> b.parameter(p.type())).toList(),
                                                                this);
                                        // discard quotation return
                                        case CoreOp.ReturnOp _ -> {}
                                        default -> block.add(op);
                                    }
                                    return block;
                                }));

    }

    private static String uniqueName(Set<String> names, String name, boolean reflectable) {
        if (names.add(name) && (!reflectable || names.add("op$" + name))) {
            return name;
        }
        for (int i = 0; ; i++) {
            String n = name + "$" + i;
            if (names.add(n) && (!reflectable || names.add("op$" + n))) {
                return n;
            }
        }
    }

    @Override
    public Block.Builder acceptOp(Block.Builder block, Op op) {
        if (!(op instanceof JavaOp.LambdaOp lop)) {
            block.add(op);
            return block;
        }
        JavaType intfType = (JavaType) lop.functionalInterface();
        List<CodeType> additionalIntfTypes = lop.additionalInterfaces();
        FunctionType signature = lop.invokableSignature();
        try {
            Class<?> intfClass = (Class<?>) intfType.erasure().resolve(lookup);
            SequencedMap<Class<?>, JavaType> additionalIntfs = new LinkedHashMap<>(additionalIntfTypes.size());
            for (CodeType additionalIntfType : additionalIntfTypes) {
                additionalIntfs.putIfAbsent((Class<?>) ((JavaType) additionalIntfType).erasure().resolve(lookup), (JavaType) additionalIntfType);
            }
            LambdaInterface lambdaInterface = funcInterface(intfClass, intfType, additionalIntfs, signature.parameterTypes());
            List<MethodType> bridges = lambdaInterface.additionalTypes();
            boolean needsAltMetafactory = !additionalIntfs.isEmpty() || !bridges.isEmpty();
            // filter out constant captures
            List<Value> captures = lop.capturedValues().stream().filter(v -> constants.evaluate(v).isEmpty()).toList();
            int i = nextLambdaIndex++;
            String implName = uniqueName(names, "lambda$" + i, lop.isReflectable());
            List<ConstantDesc> additionalBootstrapArgs = new ArrayList<>();
            if (needsAltMetafactory) {
                int flags = 0; // @@@ SeralizableLambdas are currently unsupported
                if (!additionalIntfs.isEmpty()) {
                    flags |= LambdaMetafactory.FLAG_MARKERS;
                }
                if (!bridges.isEmpty()) {
                    flags |= LambdaMetafactory.FLAG_BRIDGES;
                }
                additionalBootstrapArgs.add(flags);
                if (!additionalIntfs.isEmpty()) {
                    additionalBootstrapArgs.add(additionalIntfs.size());
                    for (Class<?> cls : additionalIntfs.sequencedKeySet()) {
                        additionalBootstrapArgs.add(cls.describeConstable().get());
                    }
                }
                if (!bridges.isEmpty()) {
                    additionalBootstrapArgs.add(bridges.size());
                    for (MethodType mt : bridges) {
                        additionalBootstrapArgs.add(mt.describeConstable().get());
                    }
                }
            }
            DirectMethodHandleDesc lambdaMetafactory = needsAltMetafactory
                    ? DMHD_LAMBDA_ALT_METAFACTORY : DMHD_LAMBDA_METAFACTORY;
            FuncOp quotation = lambdaToQuotation(lop);
            if (lop.isReflectable()) {
                String modelName = "op$" + implName;
                modelsToBuild.put(modelName, quotation);
                lambdaMetafactory = needsAltMetafactory
                        ? DMHD_REFLECTABLE_LAMBDA_ALT_METAFACTORY
                        : DMHD_REFLECTABLE_LAMBDA_METAFACTORY;
            }
            functions.add(quotationToImpl(implName, quotation));

            ClassDesc[] captureTypes = captures.stream()
                    .map(Value::type).map(LambdaExpansionTransformer::toClassDesc).toArray(ClassDesc[]::new);
            Op.Result r = block.add(new DynamicFuncCallOp(
                    lop.functionalInterface(),
                    block.context().getValues(captures),
                    implName,
                    lambdaMetafactory,
                    lambdaInterface.name(),
                    MethodTypeDesc.of(intfType.toNominalDescriptor(), captureTypes),
                    lambdaInterface.type().describeConstable().get(),
                    MethodRef.toNominalDescriptor(signature),
                    additionalBootstrapArgs));
            block.context().mapValue(lop.result(), r);
            return block;
        } catch (ReflectiveOperationException e) {
            throw new IllegalArgumentException(e);
        }
    }

    private static ClassDesc toClassDesc(CodeType t) {
        return switch (t) {
            case VarType vt -> toClassDesc(vt.valueType());
            case JavaType jt -> jt.toNominalDescriptor();
            default -> throw new IllegalArgumentException("Bad type: " + t);
        };
    }

    private record LambdaInterface(String name, MethodType type, List<MethodType> additionalTypes) {};

    private LambdaInterface funcInterface(Class<?> intfc, JavaType intft, SequencedMap<Class<?>, JavaType> addintfs, List<CodeType> paramTypes) {
        List<Method> intfcMethods = List.of(intfc.getMethods());
        Map<String, Set<Method>> allMethods = Stream.concat(intfcMethods.stream(), addintfs.sequencedKeySet().stream()
                .flatMap(ifc -> Stream.of(ifc.getMethods())))
                .filter(m -> !Modifier.isStatic(m.getModifiers()))
                .collect(Collectors.groupingBy(Method::getName, Collectors.toSet()));
        Method candidate = null;
        for (Method m : intfcMethods) {
            String methodName = m.getName();
            if (Modifier.isAbstract(m.getModifiers())
                    && !isObjectMethod(m)
                    && allMethods.getOrDefault(methodName, Set.of()).stream().noneMatch(mth -> {
                        return mth.isDefault()
                                && mth.getDeclaringClass() != m.getDeclaringClass()
                                && m.getDeclaringClass().isAssignableFrom(mth.getDeclaringClass())
                                && Arrays.equals(mth.getParameterTypes(), m.getParameterTypes());
                    })) {
                if (candidate == null || (candidate.getTypeParameters().length != 0 && m.getTypeParameters().length == 0)) {
                    candidate = m;
                } else if (!m.getName().equals(candidate.getName())) {
                    throw new IllegalArgumentException("Not a single-method interface: " + intfc.getName());
                }
            }
        }
        if (candidate == null) {
            throw new IllegalArgumentException("No method in: " + intfc.getName() + " matching: " + paramTypes);
        }
        String methodName = candidate.getName();
        MethodType methodType = methodType(candidate);
        Map<MethodType, Set<Method>> signatures = allMethods.getOrDefault(methodName, Set.of()).stream()
                .filter(m -> !isObjectMethod(m))
                .collect(Collectors.groupingBy(m -> methodType(m), Collectors.toSet()));
        signatures.remove(methodType);
        List<MethodType> additionalTypes = new ArrayList<>();
        Map<Class<?>, Map<TypeVariable<?>, JavaType>> bindings = null;
        for (Map.Entry<MethodType, Set<Method>> entry : signatures.entrySet()) {
            MethodType type = entry.getKey();
            Set<Method> methods = entry.getValue();
            List<Method> defaultMethods = methods.stream()
                    .filter(Method::isDefault)
                    .filter(m -> methods.stream().noneMatch(mth -> {
                        return m.getDeclaringClass() != mth.getDeclaringClass()
                                && m.getDeclaringClass().isAssignableFrom(mth.getDeclaringClass());
                    })).toList();
            if (defaultMethods.size() == 1) {
                Method m = defaultMethods.getFirst();
                if (!m.isBridge() && m.getParameterCount() == candidate.getParameterCount()) {
                    try {
                        if (bindings == null) {
                            Map<Class<?>, Map<TypeVariable<?>, JavaType>> tmp = new HashMap<>();
                            bind(intfc, intft, tmp);
                            for (Map.Entry<Class<?>, JavaType> e : addintfs.entrySet()) {
                                bind(e.getKey(), e.getValue(), tmp);
                            }
                            bindings = tmp;
                        }
                        if (isSubsignature(candidate, m, bindings)) {
                            additionalTypes.add(type);
                        }
                    } catch (TypeNotPresentException | NoClassDefFoundError e) {
                        // do not produce bridge method for signature types unavailable
                        // to the generator
                    }
                }
            } else {
                additionalTypes.add(type);
            }
        }
        return new LambdaInterface(methodName, methodType, additionalTypes);
    }

    private static boolean isObjectMethod(Method m) {
        String methodName = m.getName();
        return (m.getReturnType() == String.class
                && m.getParameterCount() == 0
                && methodName.equals("toString"))
                || (m.getReturnType() == int.class
                && m.getParameterCount() == 0
                && methodName.equals("hashCode"))
                || (m.getReturnType() == boolean.class
                && m.getParameterCount() == 1
                && m.getParameterTypes()[0] == Object.class
                && methodName.equals("equals"));
    }

    private static MethodType methodType(Method m) {
        return MethodType.methodType(m.getReturnType(), m.getParameterTypes());
    }

    private static void bind(Class<?> cls, JavaType type, Map<Class<?>, Map<TypeVariable<?>, JavaType>> clsBindings) {
        bind(cls, type instanceof ClassType ct ? ct.typeArguments() : List.of(), false, clsBindings);
    }

    private static void bind(Class<?> cls, List<JavaType> args, boolean erased, Map<Class<?>, Map<TypeVariable<?>, JavaType>> clsBindings) {
        if (!clsBindings.containsKey(cls)) {
            TypeVariable<?>[] tvars = cls.getTypeParameters();
            Map<TypeVariable<?>, JavaType> bindings = new HashMap<>();
            for (int i = 0; i < args.size() && i < tvars.length; i++) {
                JavaType arg = args.get(i);
                if (arg instanceof jdk.incubator.code.dialect.java.WildcardType w) {
                    // preserve capture identity as projection can hide the original erasure
                    arg = JavaType.typeVar("cap#" + i, (ClassType) JavaType.type(cls), JavaType.VOID);
                }
                bindings.put(tvars[i], arg);
            }
            clsBindings.put(cls, bindings);
            boolean eraseParents = erased || tvars.length > 0 && args.isEmpty();
            Type[] parents = eraseParents ? cls.getInterfaces() : cls.getGenericInterfaces();
            for (Type parent : parents) {
                if (parent instanceof ParameterizedType pt) {
                    bind((Class<?>) pt.getRawType(), boundTypes(pt.getActualTypeArguments(), false, bindings), false, clsBindings);
                } else {
                    bind((Class<?>) parent, List.of(), eraseParents, clsBindings);
                }
            }
        }
    }

    private static JavaType boundType(Type type, boolean erase, Map<TypeVariable<?>, JavaType> bindings) {
        return switch (type) {
            case GenericArrayType at -> JavaType.array(boundType(at.getGenericComponentType(), erase, bindings));
            case ParameterizedType pt -> {
                if (erase) {
                    yield JavaType.type(pt.getRawType());
                }
                Class<?> raw = (Class<?>) pt.getRawType();
                JavaType t = pt.getOwnerType() != null && !Modifier.isStatic(raw.getModifiers())
                        ? JavaType.qualified(boundType(pt.getOwnerType(), false, bindings), raw.getSimpleName())
                        : JavaType.type(raw);
                yield JavaType.parameterized(t, boundTypes(pt.getActualTypeArguments(), false, bindings));
            }
            case TypeVariable<?> tv -> {
                JavaType jt = bindings.get(tv);
                yield jt != null ? erase ? jt.erasure() : jt
                                 : boundType(tv.getBounds()[0], true, bindings);
            }
            case WildcardType wt -> wt.getLowerBounds().length > 0
                ? JavaType.wildcard(BoundKind.SUPER, boundType(wt.getLowerBounds()[0], erase, bindings))
                : JavaType.wildcard(BoundKind.EXTENDS, boundType(wt.getUpperBounds()[0], erase, bindings));
            default -> JavaType.type(type);
        };
    }

    private static List<JavaType> boundTypes(Type[] types, boolean erase, Map<TypeVariable<?>, JavaType> bindings) {
        return Stream.of(types).map(t -> boundType(t, erase, bindings)).toList();
    }

    private static boolean isSubsignature(Method candidate, Method m, Map<Class<?>, Map<TypeVariable<?>, JavaType>> clsBindings) {
        // @@@ This is an approximation of a subsignature check. For generic methods
        //     or merged signatures involving wildcards, the set of generated bridges
        //     may differ.
        Class<?> cCls = candidate.getDeclaringClass();
        Map<TypeVariable<?>, JavaType> cBnds = clsBindings.get(cCls);
        boolean cRaw = cCls.getTypeParameters().length != cBnds.size();
        if (!cRaw && candidate.getTypeParameters().length > 0) {
            return false;
        }
        List<JavaType> cParams = boundTypes(candidate.getGenericParameterTypes(), cRaw, cBnds);
        Class<?> mCls = m.getDeclaringClass();
        Map<TypeVariable<?>, JavaType> mBnds = clsBindings.get(mCls);
        boolean mRaw = mCls.getTypeParameters().length != mBnds.size();
        return !mRaw && m.getTypeParameters().length == 0
                && cParams.equals(boundTypes(m.getGenericParameterTypes(), false, mBnds))
                || cParams.equals(boundTypes(m.getGenericParameterTypes(), true, mBnds));
    }
}

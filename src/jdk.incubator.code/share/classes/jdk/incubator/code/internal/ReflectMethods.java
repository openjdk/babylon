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

package jdk.incubator.code.internal;

import com.sun.source.tree.LambdaExpressionTree;
import com.sun.source.tree.MemberReferenceTree.ReferenceMode;
import com.sun.tools.javac.code.Kinds.Kind;
import com.sun.tools.javac.code.Symbol;
import com.sun.tools.javac.code.Symbol.ClassSymbol;
import com.sun.tools.javac.code.Symbol.MethodSymbol;
import com.sun.tools.javac.code.Symbol.VarSymbol;
import com.sun.tools.javac.code.Symtab;
import com.sun.tools.javac.code.Type;
import com.sun.tools.javac.code.Type.ArrayType;
import com.sun.tools.javac.code.Type.CapturedType;
import com.sun.tools.javac.code.Type.IntersectionClassType;
import com.sun.tools.javac.code.Type.MethodType;
import com.sun.tools.javac.code.Type.StructuralTypeMapping;
import com.sun.tools.javac.code.Type.UnionClassType;
import com.sun.tools.javac.code.TypeTag;
import com.sun.tools.javac.code.Types;
import com.sun.tools.javac.comp.Attr;
import com.sun.tools.javac.comp.AttrContext;
import com.sun.tools.javac.comp.CaptureScanner;
import com.sun.tools.javac.comp.DeferredAttr.FilterScanner;
import com.sun.tools.javac.comp.Env;
import com.sun.tools.javac.comp.Flow;
import com.sun.tools.javac.comp.Lower;
import com.sun.tools.javac.comp.CodeReflectionTransformer;
import com.sun.tools.javac.comp.TypeEnvs;
import com.sun.tools.javac.file.PathFileObject;
import com.sun.tools.javac.jvm.ByteCodes;
import com.sun.tools.javac.jvm.Gen;
import com.sun.tools.javac.resources.CompilerProperties.*;
import com.sun.tools.javac.tree.JCTree;
import com.sun.tools.javac.tree.JCTree.JCAnnotation;
import com.sun.tools.javac.tree.JCTree.JCArrayAccess;
import com.sun.tools.javac.tree.JCTree.JCAssign;
import com.sun.tools.javac.tree.JCTree.JCBinary;
import com.sun.tools.javac.tree.JCTree.JCBlock;
import com.sun.tools.javac.tree.JCTree.JCCaseLabel;
import com.sun.tools.javac.tree.JCTree.JCClassDecl;
import com.sun.tools.javac.tree.JCTree.JCConstantCaseLabel;
import com.sun.tools.javac.tree.JCTree.JCDefaultCaseLabel;
import com.sun.tools.javac.tree.JCTree.JCExpression;
import com.sun.tools.javac.tree.JCTree.JCExpressionStatement;
import com.sun.tools.javac.tree.JCTree.JCFieldAccess;
import com.sun.tools.javac.tree.JCTree.JCFunctionalExpression;
import com.sun.tools.javac.tree.JCTree.JCFunctionalExpression.CodeReflectionInfo;
import com.sun.tools.javac.tree.JCTree.JCIdent;
import com.sun.tools.javac.tree.JCTree.JCLambda;
import com.sun.tools.javac.tree.JCTree.JCLiteral;
import com.sun.tools.javac.tree.JCTree.JCMemberReference;
import com.sun.tools.javac.tree.JCTree.JCMemberReference.ReferenceKind;
import com.sun.tools.javac.tree.JCTree.JCMethodDecl;
import com.sun.tools.javac.tree.JCTree.JCMethodInvocation;
import com.sun.tools.javac.tree.JCTree.JCModuleDecl;
import com.sun.tools.javac.tree.JCTree.JCNewArray;
import com.sun.tools.javac.tree.JCTree.JCNewClass;
import com.sun.tools.javac.tree.JCTree.JCReturn;
import com.sun.tools.javac.tree.JCTree.JCStatement;
import com.sun.tools.javac.tree.JCTree.JCTypeCast;
import com.sun.tools.javac.tree.JCTree.JCVariableDecl;
import com.sun.tools.javac.tree.JCTree.JCAssert;
import com.sun.tools.javac.tree.JCTree.Tag;
import com.sun.tools.javac.tree.TreeInfo;
import com.sun.tools.javac.tree.TreeMaker;
import com.sun.tools.javac.tree.TreeScanner;
import com.sun.tools.javac.util.Assert;
import com.sun.tools.javac.util.Constants;
import com.sun.tools.javac.util.Context;
import com.sun.tools.javac.util.JCDiagnostic.DiagnosticPosition;
import com.sun.tools.javac.util.ListBuffer;
import com.sun.tools.javac.util.Log;
import com.sun.tools.javac.util.Name;
import com.sun.tools.javac.util.Names;
import com.sun.tools.javac.util.Options;
import jdk.incubator.code.*;
import jdk.incubator.code.extern.DialectFactory;
import jdk.incubator.code.dialect.core.*;
import jdk.incubator.code.dialect.java.*;
import jdk.incubator.code.dialect.java.WildcardType.BoundKind;

import javax.lang.model.element.Modifier;
import javax.tools.JavaFileObject;
import java.lang.constant.ClassDesc;
import java.util.*;
import java.util.List;
import java.util.function.Function;
import java.util.function.Supplier;

import static com.sun.tools.javac.code.Flags.*;
import static com.sun.tools.javac.code.Kinds.Kind.MTH;
import static com.sun.tools.javac.code.Kinds.Kind.TYP;
import static com.sun.tools.javac.code.Kinds.Kind.VAR;
import static com.sun.tools.javac.code.TypeTag.BOT;
import static com.sun.tools.javac.code.TypeTag.CLASS;
import static com.sun.tools.javac.code.TypeTag.INT;
import static com.sun.tools.javac.code.TypeTag.METHOD;
import static com.sun.tools.javac.code.TypeTag.NONE;
import static com.sun.tools.javac.main.Option.G_CUSTOM;

import java.io.IOException;
import java.io.OutputStream;
import java.lang.classfile.ClassFile;
import java.lang.classfile.ClassTransform;
import java.lang.classfile.attribute.InnerClassInfo;
import java.lang.classfile.attribute.InnerClassesAttribute;
import java.lang.classfile.attribute.NestHostAttribute;
import java.lang.invoke.MethodHandles;
import javax.tools.JavaFileManager;
import javax.tools.StandardLocation;
import jdk.incubator.code.bytecode.BytecodeGenerator;

/**
 * This a tree translator that adds the code model to all method declaration marked
 * with the {@code Reflect} annotation. The model is expressed using the code
 * reflection API (see {@code jdk.incubator.code}).
 */
public class ReflectMethods extends TreeTranslatorPrev {
    protected static final Context.Key<ReflectMethods> reflectMethodsKey = new Context.Key<>();

    public static ReflectMethods instance(Context context) {
        ReflectMethods instance = context.get(reflectMethodsKey);
        if (instance == null)
            instance = new ReflectMethods(context);
        return instance;
    }

    private final Types types;
    private final Names names;
    private final Symtab syms;
    private final Gen gen;
    private final Log log;
    private final Lower lower;
    private final TypeEnvs typeEnvs;
    private final Attr attr;
    private final Flow flow;
    private final CodeReflectionSymbols crSyms;
    private final boolean dumpIR;
    private final boolean lineDebugInfo;
    private final boolean reflectAll;

    private TreeMaker make;
    private SequencedMap<Op, Name> ops;
    private Symbol.ClassSymbol currentClassSym;
    private boolean codeReflectionEnabled = false;
    private final Map<Symbol, List<Symbol>> localCaptures = new HashMap<>();

    @SuppressWarnings("this-escape")
    protected ReflectMethods(Context context) {
        context.put(reflectMethodsKey, this);
        Options options = Options.instance(context);
        dumpIR = options.isSet("dumpIR");
        lineDebugInfo =
                options.isUnset(G_CUSTOM) ||
                        options.isSet(G_CUSTOM, "lines");
        reflectAll = options.isSet("reflectAll");
        names = Names.instance(context);
        syms = Symtab.instance(context);
        types = Types.instance(context);
        gen = Gen.instance(context);
        log = Log.instance(context);
        lower = Lower.instance(context);
        typeEnvs = TypeEnvs.instance(context);
        attr = Attr.instance(context);
        flow = Flow.instance(context);
        crSyms = CodeReflectionSymbols.instance(context);
    }

    @Override
    public void visitVarDef(JCVariableDecl tree) {
        boolean prevCodeReflectionEnabled = codeReflectionEnabled;
        try {
            codeReflectionEnabled = codeReflectionEnabled ||
                    tree.sym.attribute(crSyms.codeReflectionType.tsym) != null;
            super.visitVarDef(tree);
        } finally {
            codeReflectionEnabled = prevCodeReflectionEnabled;
        }
    }

    boolean isInsideInnerOrLocalClass() {
        return currentClassSym.type.getEnclosingType().hasTag(CLASS) ||
                currentClassSym.isDirectlyOrIndirectlyLocal();
    }

    @Override
    public void visitMethodDef(JCMethodDecl tree) {
        boolean isReflectable = !tree.sym.isConstructor() && isReflectable(tree);
        if (isReflectable) {
            if (isInsideInnerOrLocalClass()) {
                // Reflectable methods in local classes are not supported
                log.warning(tree, Warnings.ReflectableMethodInnerClass(currentClassSym.enclClass()));
                super.visitMethodDef(tree);
                return;
            } else {
                // if the method is annotated, scan it
                BodyScanner bodyScanner = new BodyScanner(tree);
                CoreOp.FuncOp funcOp = bodyScanner.scanMethod();
                if (dumpIR) {
                    // dump the method IR if requested
                    log.note(Notes.ReflectableMethodIrDump(tree.sym.enclClass(), tree.sym, funcOp.toText()));
                }
                if (ops == null) ops = new LinkedHashMap<>();
                ops.put(funcOp, methodName(symbolToErasedMethodRef(tree.sym)));
            }
        }
        boolean prevCodeReflectionEnabled = codeReflectionEnabled;
        try {
            codeReflectionEnabled = isReflectable;
            super.visitMethodDef(tree);
        } finally {
            codeReflectionEnabled = prevCodeReflectionEnabled;
        }
    }

    @Override
    public void visitModuleDef(JCModuleDecl that) {
        // do nothing
    }

    @Override
    public void visitClassDef(JCClassDecl tree) {
        SequencedMap<Op, Name> prevOps = ops;
        Symbol.ClassSymbol prevClassSym = currentClassSym;
        JavaFileObject prev = log.useSource(tree.sym.sourcefile);
        computeCapturesIfNeeded(tree);
        try {
            currentClassSym = tree.sym;
            ops = null;
            super.visitClassDef(tree);
            if (ops != null) {
                tree = new JCReflectMethodsClassDecl(tree, ops);
                // store the tree for later phases
                Env<AttrContext> classEnv = typeEnvs.get(tree.sym);
                classEnv.tree = tree;
                classEnv.enclClass = tree;
            }
        } finally {
            ops = prevOps;
            currentClassSym = prevClassSym;
            result = tree;
            log.useSource(prev);
        }
    }

    void computeCapturesIfNeeded(JCClassDecl tree) {
        if (tree.sym.isDirectlyOrIndirectlyLocal() && !localCaptures.containsKey(tree.sym)) {
            // we need to keep track of captured locals using same strategy as Lower
            class FreeVarScanner extends Lower.FreeVarCollector {
                FreeVarScanner() {
                    lower.super(tree);
                }

                @Override
                protected void addFreeVars(ClassSymbol c) {
                    localCaptures.getOrDefault(c, List.of())
                            .forEach(s -> addFreeVar((VarSymbol)s));
                }
            }
            FreeVarScanner fvs = new FreeVarScanner();
            localCaptures.put(tree.sym, List.copyOf(fvs.analyzeCaptures()));
        }
    }

    @Override
    public void visitLambda(JCLambda tree) {
        boolean isReflectable = isReflectable(tree);
        if (isReflectable) {
            if (isInsideInnerOrLocalClass()) {
                // Reflectable lambdas in local classes are not supported
                log.warning(tree, Warnings.ReflectableLambdaInnerClass(currentClassSym.enclClass()));
                super.visitLambda(tree);
                return;
            }

            // quoted lambda - scan it
            BodyScanner bodyScanner = new BodyScanner(tree);
            CoreOp.FuncOp funcOp = bodyScanner.scanLambda();
            if (dumpIR) {
                // dump the method IR if requested
                log.note(Notes.ReflectableLambdaIrDump(funcOp.toText()));
            }
            tree.codeReflectionInfo = reflectLambda(funcOp);
        }
        boolean prevCodeReflectionEnabled = codeReflectionEnabled;
        try {
            codeReflectionEnabled = isReflectable;
            super.visitLambda(tree);
        } finally {
            codeReflectionEnabled = prevCodeReflectionEnabled;
        }
    }

    @Override
    public void visitReference(JCMemberReference tree) {
        MemberReferenceToLambda memberReferenceToLambda = new MemberReferenceToLambda(tree, currentClassSym);
        JCLambda lambdaTree = memberReferenceToLambda.lambda();

        if (isReflectable(tree)) {
            if (isInsideInnerOrLocalClass()) {
                // Reflectable method references in local classes are not supported
                log.warning(tree, Warnings.ReflectableMrefInnerClass(currentClassSym.enclClass()));
                super.visitReference(tree);
                return;
            }

            // quoted lambda - scan it
            BodyScanner bodyScanner = new BodyScanner(lambdaTree);
            CoreOp.FuncOp funcOp = bodyScanner.scanLambda();
            if (dumpIR) {
                // dump the method IR if requested
                log.note(Notes.ReflectableMrefIrDump(funcOp.toText()));
            }
            tree.codeReflectionInfo = reflectLambda(funcOp);
        }
        super.visitReference(tree);
    }

    CodeReflectionInfo reflectLambda(Op op) {
        if (ops == null) ops = new LinkedHashMap<>();
        var snapshot = ops;
        return new CodeReflectionInfo(name -> snapshot.put(op, names.fromString("op$").append(name)), crSyms.reflectableLambdaMetafactory);
    }

    Name methodName(MethodRef method) {
        char[] sigCh = method.toString().toCharArray();
        for (int i = 0; i < sigCh.length; i++) {
            switch (sigCh[i]) {
                case '.', ';', '[', '/' -> sigCh[i] = '$';
            }
        }
        return names.fromChars(sigCh, 0, sigCh.length);
    }

    // @@@ Retain enum for when we might add another storage to test
    // and compare
    private enum CodeModelStorageOption {
        CODE_BUILDER;

        public static CodeModelStorageOption parse(String s) {
            if (s == null) {
                return CodeModelStorageOption.CODE_BUILDER;
            }
            return CodeModelStorageOption.valueOf(s);
        }
    }

    public JCTree translateTopLevelClass(JCTree cdef, TreeMaker make) {
        // note that this method does NOT support recursion.
        this.make = make;
        return translate(cdef);
    }

    public CoreOp.FuncOp getMethodBody(Symbol.ClassSymbol classSym, JCMethodDecl methodDecl, JCBlock attributedBody, TreeMaker make) {
        // if the method is annotated, scan it
        // Called from JavacElements::getBody
        try {
            this.make = make;
            currentClassSym = classSym;
            // same checks as in ReflectMethods::visitMethodDef
            boolean isReflectable = !methodDecl.sym.isConstructor() && isReflectable(methodDecl);
            if (isReflectable && !isInsideInnerOrLocalClass()) {
                BodyScanner bodyScanner = new BodyScanner(methodDecl);
                return bodyScanner.scanMethod(attributedBody);
            } else {
                return null;
            }
        } finally {
            currentClassSym = null;
            this.make = null;
        }
    }

    static class BodyStack {
        final BodyStack parent;

        // Tree associated with body
        final JCTree tree;

        // Body to add blocks
        final Body.Builder body;
        // Current block to add operations
        Block.Builder block;

        // Map of symbols (method arguments and local variables) to varOp or local constant initializer values
        final Map<Symbol, Value> localToOp;

        // Label
        Map.Entry<String, Op.Result> label;

        BodyStack(BodyStack parent, JCTree tree, FunctionType bodySignature) {
            this.parent = parent;

            this.tree = tree;

            this.body = Body.Builder.of(parent != null ? parent.body : null, bodySignature);
            this.block = body.entryBlock();

            this.localToOp = new LinkedHashMap<>(); // order is important for captured values
        }

        public void setLabel(String labelName, Op.Result labelValue) {
            if (label != null) {
                throw new IllegalStateException("Label already defined: " + labelName);
            }
            label = Map.entry(labelName, labelValue);
        }
    }

    class BodyScanner extends TreeScannerPrev {
        private final JCTree tree;
        private final Name name;
        private final BodyStack top;
        private BodyStack stack;
        private Op lastOp;
        private Value result;
        private Type pt = Type.noType;
        private final boolean isLambdaReflectable;
        private Type bodyTarget;

        BodyScanner(JCMethodDecl tree) {
            this.tree = tree;
            this.name = tree.name;
            this.isLambdaReflectable = false;

            List<CodeType> parameters = new ArrayList<>();
            int blockArgOffset = 0;
            // Instance methods model "this" as an additional argument occurring
            // before all other arguments.
            // @@@ Inner classes.
            // We need to capture all "this", in nested order, as arguments.
            if (!tree.getModifiers().getFlags().contains(Modifier.STATIC)) {
                parameters.add(typeToCodeType(tree.sym.owner.type));
                blockArgOffset++;
            }
            tree.sym.type.getParameterTypes().stream().map(ReflectMethods.this::typeToCodeType).forEach(parameters::add);

            FunctionType bodySignature = CoreType.functionType(
                    typeToCodeType(tree.sym.type.getReturnType()), parameters);

            this.stack = this.top = new BodyStack(null, tree.body, bodySignature);

            // @@@ this as local variable? (it can never be stored to)
            for (int i = 0 ; i < tree.params.size() ; i++) {
                Op.Result paramOp = append(CoreOp.var(
                        tree.params.get(i).name.toString(),
                        top.block.parameters().get(blockArgOffset + i)));
                top.localToOp.put(tree.params.get(i).sym, paramOp);
            }

            bodyTarget = tree.sym.type.getReturnType();
        }

        BodyScanner(JCLambda tree) {
            this.tree = tree;
            this.name = names.fromString("quotedLambda");
            this.isLambdaReflectable = true;

            ReflectableLambdaCaptureScanner lambdaCaptureScanner =
                    new ReflectableLambdaCaptureScanner(tree);

            List<VarSymbol> capturedSymbols = lambdaCaptureScanner.analyzeCaptures();
            int blockParamOffset = 0;

            ListBuffer<Type> capturedTypes = new ListBuffer<>();
            if (lambdaCaptureScanner.capturesThis) {
                capturedTypes.add(currentClassSym.type);
                blockParamOffset++;
            }
            for (Symbol s : capturedSymbols) {
                capturedTypes.add(s.type);
            }

            FunctionType mtDesc = CoreType.functionType(CoreOp.QuotedOp.QUOTED_OP_TYPE,
                    capturedTypes.toList().map(ReflectMethods.this::typeToCodeType));

            this.stack = this.top = new BodyStack(null, tree.body, mtDesc);

            // add captured variables mappings
            for (int i = 0 ; i < capturedSymbols.size() ; i++) {
                Symbol capturedSymbol = capturedSymbols.get(i);
                var capturedArg = top.block.parameters().get(blockParamOffset + i);
                top.localToOp.put(capturedSymbol,
                        append(CoreOp.var(capturedSymbol.name.toString(), capturedArg)));
            }

            // add captured constant mappings
            for (Map.Entry<Symbol, Object> constantCapture : lambdaCaptureScanner.constantCaptures.entrySet()) {
                Symbol capturedSymbol = constantCapture.getKey();
                top.localToOp.put(capturedSymbol,
                        append(CoreOp.constant(typeToCodeType(capturedSymbol.type),
                                constantCapture.getValue())));
            }

            bodyTarget = tree.target.getReturnType();
        }

        /**
         * Compute the set of local variables captured by a reflectable lambda expression.
         * Inspired from LambdaToMethod's LambdaCaptureScanner.
         */
        class ReflectableLambdaCaptureScanner extends CaptureScanner {
            boolean capturesThis;
            Set<ClassSymbol> seenClasses = new HashSet<>();
            Map<Symbol, Object> constantCaptures = new LinkedHashMap<>();

            ReflectableLambdaCaptureScanner(JCLambda ownerTree) {
                super(ownerTree);
            }

            @Override
            public void visitClassDef(JCClassDecl tree) {
                computeCapturesIfNeeded(tree);
                seenClasses.add(tree.sym);
                super.visitClassDef(tree);
            }

            @Override
            public void visitIdent(JCIdent tree) {
                if (!tree.sym.isStatic() &&
                        tree.sym.owner.kind == TYP &&
                        (tree.sym.kind == VAR || tree.sym.kind == MTH) &&
                        !seenClasses.contains(tree.sym.owner)) {
                    // a reference to an enclosing field or method, we need to capture 'this'
                    capturesThis = true;
                } else if (tree.sym instanceof VarSymbol vsym &&
                        vsym.getConstValue() != null &&
                        vsym.owner.kind == MTH &&
                        !isVarSeen(vsym)) {
                    // record the constant value associated with this
                    constantCaptures.put(tree.sym, vsym.getConstValue());
                } else {
                    // might be a local capture
                    super.visitIdent(tree);
                }
            }

            @Override
            public void visitSelect(JCFieldAccess tree) {
                if (tree.sym.kind == VAR &&
                        (tree.sym.name == names._this ||
                                tree.sym.name == names._super) &&
                        !seenClasses.contains(tree.sym.type.tsym)) {
                    capturesThis = true;
                }
                super.visitSelect(tree);
            }

            @Override
            public void visitNewClass(JCNewClass tree) {
                super.visitNewClass(tree); // this might scan an anon class def, so we need to do that first
                if (tree.type.tsym.isDirectlyOrIndirectlyLocal()) {
                    for (Symbol c : localCaptures.get(tree.type.tsym)) {
                        addFreeVar((VarSymbol) c);
                    }
                }
                if (tree.encl == null && tree.type.tsym.hasOuterInstance()) {
                    capturesThis = true;
                }
            }

            @Override
            public void visitAnnotation(JCAnnotation tree) {
                // do nothing (annotation values look like captured instance fields)
            }
        }

        void pushBody(JCTree tree, FunctionType bodySignature) {
            stack = new BodyStack(stack, tree, bodySignature);
            lastOp = null; // reset
        }

        void popBody() {
            stack = stack.parent;
        }

        Value getVarValue(Symbol sym) {
            Value value = getValue(sym);
            Assert.check(value.type() instanceof VarType);
            return value;
        }

        Value getValue(Symbol sym) {
            BodyStack s = stack;
            while (s != null) {
                Value v = s.localToOp.get(sym);
                if (v != null) {
                    return v;
                }
                s = s.parent;
            }
            throw new NoSuchElementException(sym.toString());
        }

        Value thisValue() { // @@@: outer this?
            return top.block.parameters().get(0);
        }

        Value getLabel(String labelName) {
            BodyStack s = stack;
            while (s != null) {
                if (s.label != null && s.label.getKey().equals(labelName)) {
                    return s.label.getValue();
                }
                s = s.parent;
            }
            throw new NoSuchElementException(labelName);
        }

        private DiagnosticPosition pos() {
            JCTree current = currentNode();
            return current != null ? current : tree;
        }

        private Op.Result append(Op op) {
            return append(op, generateLocation(pos(), false), stack);
        }

        private Op.Result append(Op op, Op.Location l) {
            return append(op, l, stack);
        }

        private Op.Result append(Op op, Op.Location l, BodyStack stack) {
            lastOp = op;
            op.setLocation(l);
            return stack.block.add(op);
        }

        Op.Location generateLocation(DiagnosticPosition pos, boolean includeSourceReference) {
            if (!lineDebugInfo) {
                return Op.Location.NO_LOCATION;
            }

            int startPos = pos.getStartPosition();
            int line = log.currentSource().getLineNumber(startPos);
            int col = log.currentSource().getColumnNumber(startPos, false);
            String path;
            if (includeSourceReference) {
                path = PathFileObject.getSimpleName(log.currentSourceFile());
            } else {
                path = null;
            }
            return new Op.Location(path, line, col);
        }

        private void appendReturnOrUnreachable(JCTree body) {
            // Append only if an existing terminating operation is not present
            if (lastOp == null || !(lastOp instanceof Op.Terminating)) {
                // If control can continue after the body append return.
                // Otherwise, append unreachable.
                if (isAliveAfter(body)) {
                    append(CoreOp.return_());
                } else {
                    append(CoreOp.unreachable());
                }
            }
        }

        private boolean isAliveAfter(JCTree node) {
            return flow.aliveAfter(typeEnvs.get(currentClassSym), node, make);
        }

        private void appendTerminating(Supplier<Op.Terminating> sop) {
            // Append only if an existing terminating operation is not present
            if (lastOp == null || !(lastOp instanceof Op.Terminating)) {
                append(sop.get());
            }
        }

        public Value toValue(JCExpression expression, Type targetType) {
            result = null; // reset
            Type prevPt = pt;
            try {
                pt = targetType;
                scan(expression);
                return (result == null || targetType.hasTag(TypeTag.VOID) || targetType.hasTag(NONE)) ?
                        result : coerce(result, expression.type, targetType);
            } finally {
                pt = prevPt;
            }
        }

        public Value toValue(JCExpression expression) {
            return toValue(expression, Type.noType);
        }

        public Value toValue(JCTree.JCStatement statement) {
            result = null; // reset
            scan(statement);
            return result;
        }

        Value coerce(Value sourceValue, Type sourceType, Type targetType) {
            // primitive target requires care: if target is "int", but source
            // expression has (after type subst) type "Integer", we should still
            // emit a synthetic cast to "Integer" (if needed)
            Type refTarget = targetType.isPrimitive() ?
                    codeTypeToType(sourceValue.type()) :
                    targetType;

            if (sourceType.isReference() && refTarget.isReference() &&
                    !types.isSubtype(types.erasure(sourceType), types.erasure(refTarget))) {
                // the generated synthetic cast uses a raw type as type operand,
                // but preserves full static type info in the result type
                sourceValue = append(JavaOp.cast(typeToCodeType(refTarget),
                        typeToCodeType(types.erasure(refTarget)), sourceValue));
            }
            return convert(sourceValue, targetType);
        }

        Value boxIfNeeded(Value exprVal) {
            Type source = codeTypeToType(exprVal.type());
            return source.hasTag(NONE) ?
                    exprVal : convert(exprVal, types.boxedTypeOrType(source));
        }

        Value unboxIfNeeded(Value exprVal) {
            Type source = codeTypeToType(exprVal.type());
            return source.hasTag(NONE) ?
                    exprVal : convert(exprVal, types.unboxedTypeOrType(source));
        }

        Value convert(Value exprVal, Type target) {
            Type source = codeTypeToType(exprVal.type());
            boolean sourcePrimitive = source.isPrimitive();
            boolean targetPrimitive = target.isPrimitive();
            if (target.hasTag(NONE)) {
                return exprVal;
            } else if (sourcePrimitive == targetPrimitive) {
                if (!sourcePrimitive || types.isSameType(source, target)) {
                    return exprVal;
                } else {
                    // implicit primitive conversion
                    return append(JavaOp.conv(typeToCodeType(target), exprVal));
                }
            } else if (sourcePrimitive) {
                // we need to box
                Type unboxedTarget = types.unboxedType(target);
                if (!unboxedTarget.hasTag(NONE)) {
                    // non-Object target
                    if (!types.isConvertible(source, unboxedTarget)) {
                        exprVal = convert(exprVal, unboxedTarget);
                    }
                    return box(exprVal, target);
                } else {
                    // Object target
                    return box(exprVal, types.boxedClass(source).type);
                }
            } else {
                // we need to unbox
                Value unboxedVal = unbox(exprVal, source, target, types.unboxedType(source));
                return convert(unboxedVal, target); // to perform necessary widening conversion if needed
            }
        }

        Value box(Value valueExpr, Type box) {
            // Boxing is a static method e.g., java.lang.Integer::valueOf(int)java.lang.Integer
            MethodRef boxMethod = MethodRef.method(typeToCodeType(box), names.valueOf.toString(),
                    CoreType.functionType(typeToCodeType(box), typeToCodeType(types.unboxedType(box))));
            return append(JavaOp.invoke(boxMethod, valueExpr));
        }

        Value unbox(Value valueExpr, Type box, Type primitive, Type unboxedType) {
            if (unboxedType.hasTag(NONE)) {
                // Object target, first downcast to correct wrapper type
                unboxedType = primitive;
                box = types.boxedClass(unboxedType).type;
                valueExpr = append(JavaOp.cast(typeToCodeType(box), valueExpr));
            }
            // Unboxing is a virtual method e.g., java.lang.Integer::intValue()int
            MethodRef unboxMethod = MethodRef.method(typeToCodeType(box),
                    unboxedType.tsym.name.append(names.Value).toString(),
                    CoreType.functionType(typeToCodeType(unboxedType)));
            return append(JavaOp.invoke(unboxMethod, valueExpr));
        }

        @Override
        public void visitVarDef(JCVariableDecl tree) {
            JavaType javaType = typeToCodeType(tree.type);
            if (tree.init != null) {
                Value initOp = toValue(tree.init, tree.type);
                // constant locals bind to the initializer result
                result = tree.sym.getConstantValue() != null
                        ? initOp : append(CoreOp.var(tree.name.toString(), javaType, initOp));
            } else {
                // Uninitialized
                result = append(CoreOp.var(tree.name.toString(), javaType));
            }
            stack.localToOp.put(tree.sym, result);
        }

        @Override
        public void visitAssign(JCAssign tree) {
            // Consume top node that applies to write access
            JCTree lhs = TreeInfo.skipParens(tree.lhs);
            Type target = tree.lhs.type;
            switch (lhs.getTag()) {
                case IDENT: {
                    JCIdent assign = (JCIdent) lhs;

                    // Scan the rhs, the assign expression result is its input
                    result = toValue(tree.rhs, target);

                    Symbol sym = assign.sym;
                    switch (sym.getKind()) {
                        case LOCAL_VARIABLE, BINDING_VARIABLE, PARAMETER, EXCEPTION_PARAMETER -> {
                            Value varOp = getVarValue(sym);
                            append(CoreOp.varStore(varOp, result));
                        }
                        case FIELD -> {
                            FieldRef fd = symbolToErasedFieldRef(sym, symbolSiteType(sym));
                            if (sym.isStatic()) {
                                append(JavaOp.fieldStore(fd, result));
                            } else {
                                append(JavaOp.fieldStore(fd, thisValue(), result));
                            }
                        }
                        default -> throw unreachable();
                    }
                    break;
                }
                case SELECT: {
                    JCFieldAccess assign = (JCFieldAccess) lhs;

                    Value receiver = toValue(assign.selected);

                    // Scan the rhs, the assign expression result is its input
                    result = toValue(tree.rhs, target);

                    Symbol sym = assign.sym;
                    FieldRef fr = symbolToErasedFieldRef(sym, assign.selected.type);
                    if (sym.isStatic()) {
                        append(JavaOp.fieldStore(fr, result));
                    } else {
                        append(JavaOp.fieldStore(fr, receiver, result));
                    }
                    break;
                }
                case INDEXED: {
                    JCArrayAccess assign = (JCArrayAccess) lhs;

                    Value array = toValue(assign.indexed);
                    Value index = toValue(assign.index, syms.intType);

                    // Scan the rhs, the assign expression result is its input
                    result = toValue(tree.rhs, target);

                    append(JavaOp.arrayStoreOp(array, index, result));
                    break;
                }
                default:
                    throw unreachable();
            }
        }

        @Override
        public void visitAssignop(JCTree.JCAssignOp tree) {
            if (tree.operator.opcode == ByteCodes.string_add) {
                // string concat
                applyCompoundAssign(tree.lhs, lhs -> {
                    Type rhsType = tree.rhs.type;
                    Value rhs = toValue(tree.rhs,
                            rhsType.hasTag(BOT) ? syms.stringType : rhsType);
                    // lhs cannot have null type, no target type needed
                    Value assignOpResult = append(JavaOp.concat(lhs, rhs));
                    return result = convert(assignOpResult, tree.type);
                });
            } else {
                // arithmetic op
                applyCompoundAssign(tree.lhs, lhs -> {
                    Type lhsType = tree.operator.type.getParameterTypes().head;
                    Type rhsType = tree.operator.type.getParameterTypes().tail.head;

                    // We need to first convert LHS, then process RHS
                    // as described in JLS 15.26.2
                    lhs = convert(lhs, lhsType);
                    Value rhs = toValue(tree.rhs, rhsType);

                    Value assignOpResult = switch (tree.getTag()) {

                        // Arithmetic operations
                        case PLUS_ASG -> append(JavaOp.add(lhs, rhs));
                        case MINUS_ASG -> append(JavaOp.sub(lhs, rhs));
                        case MUL_ASG -> append(JavaOp.mul(lhs, rhs));
                        case DIV_ASG -> append(JavaOp.div(lhs, rhs));
                        case MOD_ASG -> append(JavaOp.mod(lhs, rhs));

                        // Bitwise operations (including their boolean variants)
                        case BITOR_ASG -> append(JavaOp.or(lhs, rhs));
                        case BITAND_ASG -> append(JavaOp.and(lhs, rhs));
                        case BITXOR_ASG -> append(JavaOp.xor(lhs, rhs));

                        // Shift operations
                        case SL_ASG -> append(JavaOp.lshl(lhs, rhs));
                        case SR_ASG -> append(JavaOp.ashr(lhs, rhs));
                        case USR_ASG -> append(JavaOp.lshr(lhs, rhs));


                        default -> throw unreachable();
                    };
                    return result = convert(assignOpResult, tree.type);
                });
            }
        }

        void applyCompoundAssign(JCTree.JCExpression lhs, Function<Value, Value> scanRhs) {
            // Consume top node that applies to access
            lhs = TreeInfo.skipParens(lhs);
            switch (lhs.getTag()) {
                case IDENT -> {
                    JCIdent assign = (JCIdent) lhs;

                    Symbol sym = assign.sym;
                    switch (sym.getKind()) {
                        case LOCAL_VARIABLE, BINDING_VARIABLE, PARAMETER -> { // exception parameters not valid here!
                            Value varOp = getVarValue(sym);

                            Op.Result lhsOpValue = append(CoreOp.varLoad(varOp));
                            // Scan the rhs
                            Value r = scanRhs.apply(lhsOpValue);

                            append(CoreOp.varStore(varOp, r));
                        }
                        case FIELD -> {
                            FieldRef fr = symbolToErasedFieldRef(sym, symbolSiteType(sym));

                            Op.Result lhsOpValue;
                            CodeType resultType = typeToCodeType(assign.type);
                            if (sym.isStatic()) {
                                lhsOpValue = append(JavaOp.fieldLoad(resultType, fr));
                            } else {
                                lhsOpValue = append(JavaOp.fieldLoad(resultType, fr, thisValue()));
                            }
                            // Scan the rhs
                            Value r = scanRhs.apply(lhsOpValue);

                            if (sym.isStatic()) {
                                append(JavaOp.fieldStore(fr, r));
                            } else {
                                append(JavaOp.fieldStore(fr, thisValue(), r));
                            }
                        }
                        default -> throw unreachable();
                    }
                }
                case SELECT -> {
                    JCFieldAccess assign = (JCFieldAccess) lhs;

                    Value receiver = toValue(assign.selected);

                    Symbol sym = assign.sym;
                    FieldRef fr = symbolToErasedFieldRef(sym, assign.selected.type);

                    Op.Result lhsOpValue;
                    CodeType resultType = typeToCodeType(assign.type);
                    if (sym.isStatic()) {
                        lhsOpValue = append(JavaOp.fieldLoad(resultType, fr));
                    } else {
                        lhsOpValue = append(JavaOp.fieldLoad(resultType, fr, receiver));
                    }
                    // Scan the rhs
                    Value r = scanRhs.apply(lhsOpValue);

                    if (sym.isStatic()) {
                        append(JavaOp.fieldStore(fr, r));
                    } else {
                        append(JavaOp.fieldStore(fr, receiver, r));
                    }
                }
                case INDEXED -> {
                    JCArrayAccess assign = (JCArrayAccess) lhs;

                    Value array = toValue(assign.indexed);
                    Value index = toValue(assign.index, syms.intType);

                    Op.Result lhsOpValue = append(JavaOp.arrayLoadOp(array, index));
                    // Scan the rhs
                    Value r = scanRhs.apply(lhsOpValue);

                    append(JavaOp.arrayStoreOp(array, index, r));
                }
                default -> throw unreachable();
            }
        }

        @Override
        public void visitIdent(JCIdent tree) {
            // Visited only for read access

            Symbol sym = tree.sym;
            switch (sym.getKind()) {
                case LOCAL_VARIABLE -> {
                    if (sym instanceof VarSymbol variable && variable.getConstantValue() != null) {
                        result = getValue(sym);
                        Assert.check(!(result.type() instanceof VarType));
                    } else {
                        result = loadVar(sym);
                    }
                }
                case RESOURCE_VARIABLE, BINDING_VARIABLE, PARAMETER, EXCEPTION_PARAMETER ->
                        result = loadVar(sym);
                case FIELD, ENUM_CONSTANT -> {
                    if (sym.name.equals(names._this) || sym.name.equals(names._super)) {
                        result = thisValue();
                    } else if (top.localToOp.containsKey(sym)) {
                        // if field symbol is a key in top.localToOp
                        // we expect that we're producing the model of a lambda
                        // we also expect that the field is a constant capture and sym was mapped to VarOp result
                        Assert.check(isLambdaReflectable);
                        Assert.check(sym.isStatic());
                        Assert.check(sym.isFinal());
                        result = loadVar(sym);
                    } else if (sym instanceof VarSymbol variable && variable.getConstantValue() != null) {
                        result = append(CoreOp.constant(typeToCodeType(tree.type), variable.getConstantValue()));
                    } else {
                        FieldRef fr = symbolToErasedFieldRef(sym, symbolSiteType(sym));
                        CodeType resultType = typeToCodeType(tree.type);
                        if (sym.isStatic()) {
                            result = append(JavaOp.fieldLoad(resultType, fr));
                        } else {
                            result = append(JavaOp.fieldLoad(resultType, fr, thisValue()));
                        }
                    }
                }
                case PACKAGE, INTERFACE, CLASS, ANNOTATION_TYPE, RECORD, ENUM -> {
                    result = null;
                }
                default -> throw unreachable();
            }
        }

        private Value loadVar(Symbol sym) {
            Value varOp = getVarValue(sym);
            return append(CoreOp.varLoad(varOp));
        }

        @Override
        public void visitTypeIdent(JCTree.JCPrimitiveTypeTree tree) {
            result = null;
        }

        @Override
        public void visitTypeArray(JCTree.JCArrayTypeTree tree) {
            result = null; // MyType[].class is handled in visitSelect just as MyType.class
        }

        @Override
        public void visitSelect(JCFieldAccess tree) {
            // Visited only for read access

            Type qualifierTarget = qualifierTarget(tree);
            // @@@: might cause redundant load if accessed symbol is static but the qualifier is not a type
            Value receiver = toValue(tree.selected);

            if (tree.name.equals(names._class)) {
                result = append(CoreOp.constant(JavaType.J_L_CLASS, typeToCodeType(tree.selected.type)));
            } else if (types.isArray(tree.selected.type)) {
                if (tree.sym.equals(syms.lengthVar)) {
                    result = append(JavaOp.arrayLength(receiver));
                } else {
                    throw unreachable();
                }
            } else {
                Symbol sym = tree.sym;
                switch (sym.getKind()) {
                    case FIELD, ENUM_CONSTANT -> {
                        if (sym.name.equals(names._this) || sym.name.equals(names._super)) {
                            result = thisValue();
                        } else if (sym instanceof VarSymbol variable && variable.getConstantValue() != null) {
                            if (!sym.isStatic()) {
                                // receiver null check
                                MethodRef ref = MethodRef.method(Objects.class, "requireNonNull", Object.class, Object.class);
                                append(JavaOp.invoke(JavaOp.InvokeOp.InvokeKind.STATIC, false, JavaType.J_L_OBJECT, ref, receiver));
                            }
                            result = append(CoreOp.constant(typeToCodeType(tree.type), variable.getConstantValue()));
                        } else {
                            FieldRef fr = symbolToErasedFieldRef(sym, qualifierTarget.hasTag(NONE) ?
                                    tree.selected.type : qualifierTarget);
                            CodeType resultType = typeToCodeType(tree.type);
                            if (sym.isStatic()) {
                                result = append(JavaOp.fieldLoad(resultType, fr));
                            } else {
                                result = append(JavaOp.fieldLoad(resultType, fr, receiver));
                            }
                        }
                    }
                    case PACKAGE, INTERFACE, CLASS, ANNOTATION_TYPE, RECORD, ENUM -> {
                        result = null;
                    }
                    default -> throw unreachable();
                }
            }
        }

        @Override
        public void visitIndexed(JCArrayAccess tree) {
            // Visited only for read access

            Value array = toValue(tree.indexed);

            Value index = toValue(tree.index, syms.intType);

            result = append(JavaOp.arrayLoadOp(array, index));
        }

        @Override
        public void visitApply(JCTree.JCMethodInvocation tree) {
            // @@@ Symbol.externalType, for use with inner classes

            // @@@ this.xyz(...) calls in a constructor

            JCTree meth = TreeInfo.skipParens(tree.meth);
            switch (meth.getTag()) {
                case IDENT: {
                    JCIdent access = (JCIdent) meth;

                    Symbol sym = access.sym;
                    List<Value> args = new ArrayList<>();
                    JavaOp.InvokeOp.InvokeKind ik;
                    if (!sym.isStatic()) {
                        ik = JavaOp.InvokeOp.InvokeKind.INSTANCE;
                        args.add(thisValue());
                    } else {
                        ik = JavaOp.InvokeOp.InvokeKind.STATIC;
                    }

                    args.addAll(scanMethodArguments(tree.args, tree.meth.type, tree.varargsElement));

                    MethodRef mr = symbolToErasedMethodRef(sym, symbolSiteType(sym));

                    JavaType resultType = typeToCodeType(tree.type);
                    JavaOp.InvokeOp iop = JavaOp.invoke(ik, tree.varargsElement != null,
                            resultType, mr, args);
                    Value res = append(iop);
                    if (sym.type.getReturnType().getTag() != TypeTag.VOID) {
                        result = res;
                    }
                    break;
                }
                case SELECT: {
                    JCFieldAccess access = (JCFieldAccess) meth;

                    Type qualifierTarget = qualifierTarget(access);
                    Value receiver = toValue(access.selected, qualifierTarget);

                    Symbol sym = access.sym;
                    List<Value> args = new ArrayList<>();
                    JavaOp.InvokeOp.InvokeKind ik;
                    if (!sym.isStatic()) {
                        args.add(receiver);
                        // @@@ expr.super(...) for inner class super constructor calls
                        ik = switch (access.selected) {
                            case JCIdent i when i.sym.name.equals(names._super) -> JavaOp.InvokeOp.InvokeKind.SUPER;
                            case JCFieldAccess fa when fa.sym.name.equals(names._super) -> JavaOp.InvokeOp.InvokeKind.SUPER;
                            default -> JavaOp.InvokeOp.InvokeKind.INSTANCE;
                        };
                    } else {
                        ik = JavaOp.InvokeOp.InvokeKind.STATIC;
                    }

                    args.addAll(scanMethodArguments(tree.args, tree.meth.type, tree.varargsElement));

                    MethodRef mr;
                    if (sym.owner == syms.arrayClass && sym.name == names.clone) {
                        // For array.clone use the erased selected type as the reference type,
                        // which will be an array
                        mr = MethodRef.method(
                                typeToCodeType(types.erasure(access.selected.type)),
                                names.clone.toString(),
                                JavaType.J_L_OBJECT);
                    } else {
                        Type t = qualifierTarget.hasTag(NONE) || types.isSubtype(types.erasure(access.selected.type), types.erasure(qualifierTarget))
                                ? access.selected.type : qualifierTarget;
                        mr = symbolToErasedMethodRef(sym, t);
                    }

                    // Use the actual type of the expression, tree.type, rather than meth.type.getReturnType()
                    // This ensures invocation expressions to clone on arrays and getClass are modeled
                    // with the correct result type
                    JavaType resultType = typeToCodeType(tree.type);
                    JavaOp.InvokeOp iop = JavaOp.invoke(ik, tree.varargsElement != null,
                            resultType, mr, args);
                    Value res = append(iop);
                    if (sym.type.getReturnType().getTag() != TypeTag.VOID) {
                        result = res;
                    }
                    break;
                }
                default:
                    throw unreachable();
            }
        }

        List<Value> scanMethodArguments(List<JCExpression> args, Type methodType, Type varargsElement) {
            ListBuffer<Value> argValues = new ListBuffer<>();
            com.sun.tools.javac.util.List<Type> targetTypes = methodType.getParameterTypes();
            if (varargsElement != null) {
                targetTypes = targetTypes.reverse().tail;
                for (int i = 0 ; i < args.size() - (methodType.getParameterTypes().size() - 1) ; i++) {
                    targetTypes = targetTypes.prepend(varargsElement);
                }
                targetTypes = targetTypes.reverse();
            }

            for (JCTree.JCExpression arg : args) {
                argValues.add(toValue(arg, targetTypes.head));
                targetTypes = targetTypes.tail;
            }
            return argValues.toList();
        }

        @Override
        public void visitReference(JCTree.JCMemberReference tree) {
            MemberReferenceToLambda memberReferenceToLambda = new MemberReferenceToLambda(tree, currentClassSym);
            JCVariableDecl recv = memberReferenceToLambda.receiverVar();
            if (recv != null) {
                scan(recv);
            }
            scan(memberReferenceToLambda.lambda());
        }

        Type qualifierTarget(JCFieldAccess tree) {
            Type selectedType = types.skipTypeVars(tree.selected.type, true);
            return selectedType.isCompound() ?
                    tree.sym.owner.type :
                    Type.noType;
        }

        @Override
        public void visitTypeCast(JCTree.JCTypeCast tree) {
            Type castTarget = tree.type;
            List<Type> additionalTargets = new ArrayList<>();
            if (tree.type instanceof Type.IntersectionClassType ict) {
                // TransTypes emits a component casts following source order,
                // but leaves the first component (the erasure of the intersection) last.
                Type principalComponent = ict.getExplicitComponents().head;
                castTarget = ict.getExplicitComponents().tail.head;
                additionalTargets = ict.getExplicitComponents()
                        .tail.tail.append(principalComponent);
            }
            if (tree.expr.type.hasTag(BOT)) {
                Value v = toValue(tree.expr);
                result = append(JavaOp.cast(
                        typeToCodeType(tree.type),
                        typeToCodeType(types.erasure(castTarget)),
                        v));
            } else {
                result = toValue(tree.expr, castTarget);
            }
            for (Type t : additionalTargets) {
                Type ec = types.erasure(t);
                if (!types.isSameType(ec, types.erasure(pt))) {
                    // TransTypes skip components that have same erasure
                    // as the outer target type
                    result = coerce(result, codeTypeToType(result.type()), ec);
                }
            }
        }

        @Override
        public void visitTypeTest(JCTree.JCInstanceOf tree) {
            Value target = toValue(tree.expr);
            JCTree.JCPattern pattern = tree.getPattern();
            if (pattern != null) {
                result = scanPattern(pattern, target);
            } else {
                result = append(JavaOp.instanceOf(typeToCodeType(tree.pattern.type), target));
            }
        }

        Body.Builder scanPatternAsBody(JCTree.JCPattern pattern, Value target) {
            pushBody(pattern, CoreType.functionType(JavaType.BOOLEAN));
            Value localTarget = boxIfNeeded(target);
            Value patVal = scanPattern(pattern, localTarget);
            append(CoreOp.core_yield(patVal));
            Body.Builder patternBody = stack.body;
            popBody();
            return patternBody;
        }

        Value scanPattern(JCTree.JCPattern pattern, Value target) {
            // Type of pattern
            JavaType patternType;
            if (pattern instanceof JCTree.JCBindingPattern p) {
                patternType = JavaOp.Pattern.bindingType(typeToCodeType(p.type));
            } else if (pattern instanceof JCTree.JCRecordPattern p) {
                patternType = JavaOp.Pattern.recordType(typeToCodeType(p.record.type));
            } else {
                throw unreachable(); // toplevel patterns are type test/record
            }

            // Push pattern body
            pushBody(pattern, CoreType.functionType(patternType));

            // @@@ Assumes just pattern nodes, likely will change when method patterns are supported
            //     that have expressions for any arguments (which perhaps in turn may have pattern expressions)
            List<JCVariableDecl> variables = new ArrayList<>();
            class PatternScanner extends FilterScanner {

                private Value result;

                public PatternScanner() {
                    super(Set.of(Tag.BINDINGPATTERN, Tag.RECORDPATTERN, Tag.ANYPATTERN));
                }

                @Override
                public void visitBindingPattern(JCTree.JCBindingPattern binding) {
                    JCVariableDecl var = binding.var;
                    variables.add(var);
                    boolean unnamedPatternVariable = var.name.isEmpty();
                    String bindingName = unnamedPatternVariable ? null : var.name.toString();
                    result = append(JavaOp.typePattern(typeToCodeType(var.type), bindingName));
                }

                @Override
                public void visitRecordPattern(JCTree.JCRecordPattern record) {
                    // @@@ Is always Identifier to record?
                    // scan(record.deconstructor);

                    List<Value> nestedValues = new ArrayList<>();
                    for (JCTree.JCPattern jcPattern : record.nested) {
                        // @@@ when we support ANYPATTERN, we must add result of toValue only if it's non-null
                        // because passing null to recordPattern methods will cause an error
                        nestedValues.add(toValue(jcPattern));
                    }

                    result = append(JavaOp.recordPattern(symbolToRecordTypeRef(record.record), nestedValues));
                }

                @Override
                public void visitAnyPattern(JCTree.JCAnyPattern anyPattern) {
                    result = append(JavaOp.matchAllPattern());
                }

                Value toValue(JCTree tree) {
                    result = null;
                    scan(tree);
                    return result;
                }
            }
            // Scan pattern
            Value patternValue = new PatternScanner().toValue(pattern);
            append(CoreOp.core_yield(patternValue));
            Body.Builder patternBody = stack.body;

            // Pop body
            popBody();

            // Find nearest ancestor body stack element associated with a statement tree
            // @@@ Strengthen check of tree?
            BodyStack _variablesStack = stack;
            while (!(_variablesStack.tree instanceof JCLambda)
                    && !(_variablesStack.tree instanceof JCTree.JCStatement)) {
                _variablesStack = _variablesStack.parent;
            }
            BodyStack variablesStack = _variablesStack;

            // Create pattern var ops for pattern variables using the
            // builder associated with the nearest statement tree
            BodyStack previous = stack;
            // Temporarily position the stack to where the pattern variables are to be declared
            stack = variablesStack;
            try {
                for (JCVariableDecl jcVar : variables) {
                    Op.Result op = append(CoreOp.var(jcVar.name.toString(), typeToCodeType(jcVar.type)));
                    stack.localToOp.put(jcVar.sym, op);
                }
            } finally {
                stack = previous;
            }

            // Create pattern descriptor
            List<JavaType> patternDescParams = variables.stream().map(var -> typeToCodeType(var.type)).toList();
            FunctionType matchFuncType = CoreType.functionType(JavaType.VOID, patternDescParams);

            // Create the match body, assigning pattern values to pattern variables
            Body.Builder matchBody = Body.Builder.of(patternBody.connectedAncestorBody(), matchFuncType);
            Block.Builder matchBuilder = matchBody.entryBlock();
            for (int i = 0; i < variables.size(); i++) {
                Value v = matchBuilder.parameters().get(i);
                Value var = variablesStack.localToOp.get(variables.get(i).sym);
                matchBuilder.add(CoreOp.varStore(var, v));
            }
            matchBuilder.add(CoreOp.core_yield());

            // Create the match operation
            return append(JavaOp.match(target, patternBody, matchBody));
        }

        @Override
        public void visitExec(JCExpressionStatement tree) {
            toValue(tree.expr); // no target
            result = null;
        }

        @Override
        public void visitNewClass(JCTree.JCNewClass tree) {
            if (tree.def != null) {
                scan(tree.def);
            }

            List<CodeType> argtypes = new ArrayList<>();
            Type type = tree.type;
            List<Value> args = new ArrayList<>();
            if (type.tsym.hasOuterInstance()) {
                // Obtain outer value for inner class, and add as first argument
                Value outerInstance;
                if (tree.encl == null || tree.def != null) {
                    outerInstance = thisValue();
                } else {
                    outerInstance = toValue(attr.makeNullCheck(tree.encl));
                }
                args.add(outerInstance);
                JavaType outerType = typeToCodeType(tree.constructor.innermostAccessibleEnclosingClass().erasure(types));
                argtypes.add(outerType);
            }

            MethodRef methodRef = symbolToErasedMethodRef(tree.constructor);
            argtypes.addAll(methodRef.signature().parameterTypes());
            // If an anonymous class is created with a qualified new expression,
            // prepend the qualifier to the argument list, as TransTypes normally does
            List<JCExpression> treeArgs = tree.encl != null && tree.def != null ? tree.args.prepend(attr.makeNullCheck(tree.encl)) : tree.args;
            args.addAll(scanMethodArguments(treeArgs, tree.constructorType, tree.varargsElement));

            if (tree.type.tsym.isDirectlyOrIndirectlyLocal()) {
                for (Symbol c : localCaptures.get(tree.type.tsym)) {
                    args.add(loadVar(c));
                    argtypes.add(symbolToErasedDesc(c));
                }
            }

            // Create erased method type reference for constructor, where
            // the return type declares the class to instantiate
            // We need to manually construct the constructor reference,
            // as the signature of the constructor symbol is not augmented
            // with enclosing this and captured params.
            FunctionType constructorSignature = CoreType.functionType(
                    symbolToErasedDesc(tree.constructor.owner),
                    argtypes);
            MethodRef constructorRef = MethodRef.constructor(constructorSignature);

            result = append(JavaOp.new_(tree.varargsElement != null, typeToCodeType(type), constructorRef, args));
        }

        @Override
        public void visitNewArray(JCTree.JCNewArray tree) {
            if (tree.elems != null) {
                int length = tree.elems.size();
                Op.Result a = append(JavaOp.newArray(
                        typeToCodeType(tree.type),
                        append(CoreOp.constant(JavaType.INT, length))));
                int i = 0;
                for (JCExpression elem : tree.elems) {
                    Value element = toValue(elem, types.elemtype(tree.type));
                    append(JavaOp.arrayStoreOp(
                            a,
                            append(CoreOp.constant(JavaType.INT, i)),
                            element));
                    i++;
                }

                result = a;
            } else {
                List<Value> indexes = new ArrayList<>();
                for (JCTree.JCExpression dim : tree.dims) {
                    indexes.add(toValue(dim));
                }

                JavaType arrayType = typeToCodeType(tree.type);
                MethodRef constructorRef = MethodRef.constructor(arrayType,
                        indexes.stream().map(Value::type).toList());
                result = append(JavaOp.new_(constructorRef, indexes));
            }
        }

        @Override
        public void visitLambda(JCTree.JCLambda tree) {
            final Type descriptorType = types.findDescriptorType(tree.target);
            final FunctionType lambdaType = typeToFunctionType(descriptorType);

            // Push quoted body for a reflectable lambda

            // A reflectable lambda is going to have its model wrapped in QuotedOp
            // only when we are producing the model of the lambda, thus the condition (isReflectable ...)
            // also, a lambda contained in a reflectable lambda, will not have its model wrapped in QuotedOp,
            // thus the condition (... body == tree)
            boolean toQuote = (isLambdaReflectable && this.tree == tree);
            if (toQuote) {
                pushBody(tree.body, CoreType.FUNCTION_TYPE_VOID);
            }

            // Push lambda body
            // for expression lambda, the body stack need to be mapped to the JCLambda tree
            // this ensures the logic for computing pattern variable stack, works correctly
            pushBody(tree.getBodyKind() == LambdaExpressionTree.BodyKind.EXPRESSION ? tree : tree.body, lambdaType);

            // Map lambda parameters to varOp values
            for (int i = 0; i < tree.params.size(); i++) {
                JCVariableDecl p = tree.params.get(i);
                Op.Result paramOp = append(CoreOp.var(
                        p.name.toString(),
                        stack.block.parameters().get(i)));
                stack.localToOp.put(p.sym, paramOp);
            }

            // Scan the lambda body
            Type lambdaReturnType = descriptorType.getReturnType();
            if (tree.getBodyKind() == LambdaExpressionTree.BodyKind.EXPRESSION) {
                Value exprVal = toValue(((JCExpression) tree.body), lambdaReturnType);
                if (!lambdaReturnType.hasTag(TypeTag.VOID)) {
                    append(CoreOp.return_(exprVal));
                } else {
                    appendTerminating(CoreOp::return_);
                }
            } else {
                Type prevBodyTarget = bodyTarget;
                try {
                    bodyTarget = lambdaReturnType;
                    toValue(((JCTree.JCStatement) tree.body));
                    appendReturnOrUnreachable(tree.body);
                } finally {
                    bodyTarget = prevBodyTarget;
                }
            }

            // Get the functional interface type
            Type fiType = tree.target;
            List<Type> miTypes = new ArrayList<>();
            if (fiType.isIntersection()) {
                Symbol descriptor = types.findDescriptorSymbol(fiType.tsym);
                fiType = types.asSuper(tree.target, descriptor.owner);
                for (Type t : types.directSupertypes(tree.target)) {
                    if (t.tsym != fiType.tsym && t.tsym != syms.objectType.tsym) {
                        miTypes.add(t);
                    }
                }
            }
            // build functional lambda
            Op lambdaOp = JavaOp.lambda(typeToCodeType(fiType), stack.body,
                    miTypes.stream().map(t -> typeToCodeType(t)).toList(),
                    true);

            // Pop lambda body
            popBody();

            Value lambdaResult;
            if (toQuote) {
                lambdaResult = append(lambdaOp, generateLocation(tree, true));
            } else {
                lambdaResult = append(lambdaOp);
            }

            if (toQuote) {
                append(CoreOp.core_yield(lambdaResult));
                CoreOp.QuotedOp quotedOp = CoreOp.quoted(stack.body);

                // Pop quoted body
                popBody();

                lambdaResult = append(quotedOp);
            }

            result = lambdaResult;
        }

        @Override
        public void visitIf(JCTree.JCIf tree) {
            List<Body.Builder> bodies = new ArrayList<>();

            while (tree != null) {
                JCTree.JCExpression cond = TreeInfo.skipParens(tree.cond);

                // Push if condition
                pushBody(cond,
                        CoreType.functionType(JavaType.BOOLEAN));
                Value last = toValue(cond, syms.booleanType);
                // Yield the boolean result of the condition
                append(CoreOp.core_yield(last));
                bodies.add(stack.body);

                // Pop if condition
                popBody();

                // Push if body
                pushBody(tree.thenpart, CoreType.FUNCTION_TYPE_VOID);

                scan(tree.thenpart);
                appendTerminating(CoreOp::core_yield);
                bodies.add(stack.body);

                // Pop if body
                popBody();

                JCTree.JCStatement elsepart = tree.elsepart;
                if (elsepart == null) {
                    tree = null;
                } else if (elsepart.getTag() == Tag.IF) {
                    tree = (JCTree.JCIf) elsepart;
                } else {
                    // Push else body
                    pushBody(elsepart, CoreType.FUNCTION_TYPE_VOID);

                    scan(elsepart);
                    appendTerminating(CoreOp::core_yield);
                    bodies.add(stack.body);

                    // Pop else body
                    popBody();

                    tree = null;
                }
            }

            append(JavaOp.if_(bodies));
            result = null;
        }

        @Override
        public void visitSwitchExpression(JCTree.JCSwitchExpression tree) {
            Value target = toValue(tree.selector);

            Type switchType = adaptBottom(tree.type);
            FunctionType caseBodyType = CoreType.functionType(typeToCodeType(switchType));

            List<Body.Builder> bodies = visitSwitchStatAndExpr(tree, tree.selector, target, tree.cases, caseBodyType,
                    !tree.hasUnconditionalPattern);

            result = append(JavaOp.switchExpression(caseBodyType.returnType(), target, bodies));
        }

        @Override
        public void visitSwitch(JCTree.JCSwitch tree) {
            Value target = toValue(tree.selector);

            FunctionType actionType = CoreType.FUNCTION_TYPE_VOID;

            List<Body.Builder> bodies = visitSwitchStatAndExpr(tree, tree.selector, target, tree.cases, actionType,
                    tree.patternSwitch && !tree.hasUnconditionalPattern);

            result = append(JavaOp.switchStatement(target, bodies));
        }

        private List<Body.Builder> visitSwitchStatAndExpr(JCTree tree, JCExpression selector, Value target,
                                                          List<JCTree.JCCase> cases, FunctionType caseBodyType,
                                                          boolean isDefaultCaseNeeded) {
            List<Body.Builder> bodies = new ArrayList<>();
            Map<Symbol, JCVariableDecl> prevCaseVars = new LinkedHashMap<>();
            boolean hasDefaultCase = false;

            for (JCTree.JCCase c : cases) {
                if (isDefault(c)) {
                    hasDefaultCase = true;
                }
                if (c.labels.size() == 2 && c.labels.getFirst() instanceof JCConstantCaseLabel ccl &&
                        TreeInfo.isNull(ccl.expr) && c.labels.last() instanceof JCDefaultCaseLabel) {
                    // case null, default is modeled as case null that fallthrough to default
                    // case null label body
                    pushBody(ccl, CoreType.functionType(JavaType.BOOLEAN, target.type()));
                    Block.Parameter localTarget = stack.body.entryBlock().parameters().getFirst();
                    Op.Result nullConstant = append(CoreOp.constant(target.type(), null));
                    Op.Result p = append(JavaOp.eq(localTarget, nullConstant));
                    append(CoreOp.core_yield(p));
                    Body.Builder caseNullLabel = stack.body;
                    popBody();

                    // case null action body
                    pushBody(c.body, caseBodyType);
                    append(JavaOp.switchFallthroughOp());
                    Body.Builder caseNullBody = stack.body;
                    popBody();

                    bodies.add(caseNullLabel);
                    bodies.add(caseNullBody);
                    // we let the default case to be handled by the below code
                }
                Body.Builder caseLabel = visitCaseLabel(tree, target, c);
                Body.Builder caseBody = visitCaseBody(tree, c, prevCaseVars, caseBodyType, cases.getLast() == c);
                addVars(c.stats, prevCaseVars);
                bodies.add(caseLabel);
                bodies.add(caseBody);
            }

            if (!hasDefaultCase && isDefaultCaseNeeded) {
                // label
                pushBody(tree, CoreType.functionType(JavaType.BOOLEAN));
                append(CoreOp.core_yield(append(CoreOp.constant(JavaType.BOOLEAN, true))));
                bodies.add(stack.body);
                popBody();

                // body
                pushBody(tree, caseBodyType);
                MethodRef matchException = MethodRef.constructor(MatchException.class, String.class, Throwable.class);
                Value message = append(CoreOp.constant(JavaType.J_L_STRING, null));
                Value cause = append(CoreOp.constant(JavaType.type(Throwable.class), null));
                MethodRef.constructor(MatchException.class, String.class, Throwable.class);
                append(JavaOp.throw_(
                        append(JavaOp.new_(matchException, message, cause))
                ));
                bodies.add(stack.body);
                popBody();
            }

            return bodies;
        }

        private static void addVars(com.sun.tools.javac.util.List<JCStatement> stats, Map<Symbol, JCVariableDecl> vars) {
            for (; stats.nonEmpty(); stats = stats.tail) {
                JCTree stat = stats.head;
                if (stat.hasTag(Tag.VARDEF)) {
                    vars.put(((JCVariableDecl) stat).sym, (JCVariableDecl) stat);
                }
            }
        }

        boolean handlesNull(JCTree.JCCase caseTree) {
            return caseTree.labels.stream().anyMatch(l -> l instanceof JCConstantCaseLabel constLabel &&
                    TreeInfo.isNull(constLabel.expr));
        }

        boolean isDefault(JCTree.JCCase caseTree) {
            return caseTree.labels.stream().anyMatch(l -> l instanceof JCDefaultCaseLabel);
        }

        private Value processConstantLabel(Value target, JCTree.JCConstantCaseLabel label) {
            if (target.type().equals(JavaType.J_L_STRING)) {
                return append(JavaOp.invoke(
                        MethodRef.method(Objects.class, "equals", boolean.class, Object.class, Object.class),
                        target, toValue(label.expr)));
            } else {
                // target is primitive wrapper, primitive or enum
                // if target of type Character, Byte, Short or Integer, unbox it
                if (target.type().equals(JavaType.J_L_CHARACTER) || target.type().equals(JavaType.J_L_BYTE) ||
                        target.type().equals(JavaType.J_L_SHORT) || target.type().equals(JavaType.J_L_INTEGER)) {
                    PrimitiveType pt = ((ClassType) target.type()).unbox().get();
                    target = convert(target, codeTypeToType(pt));
                }
                Object constant = label.expr.type.constValue();
                Value expr;
                if (constant != null && (target.type().equals(JavaType.BYTE) || target.type().equals(JavaType.SHORT) ||
                        target.type().equals(JavaType.CHAR) || target.type().equals(JavaType.INT))) {
                    // conversion for primitive, e.g. label (byte) 1 and selector of type int
                    expr = append(CoreOp.constant(target.type(), Constants.decode(constant, codeTypeToType(target.type()))));
                } else {
                    expr = toValue(label.expr);
                    expr = convert(expr, codeTypeToType(target.type()));
                }
                return append(JavaOp.eq(target, expr));
            }
        }

        private Body.Builder visitCaseLabel(JCTree tree, Value target, JCTree.JCCase c) {
            Body.Builder body;
            FunctionType caseLabelType = CoreType.functionType(JavaType.BOOLEAN, target.type());

            JCTree.JCCaseLabel headCl = c.labels.head;
            if (isDefault(c)) {
                // @@@ Do we need to model the default label body?
                pushBody(headCl, CoreType.functionType(JavaType.BOOLEAN));

                append(CoreOp.core_yield(append(CoreOp.constant(JavaType.BOOLEAN, true))));
                body = stack.body;

                // Pop label
                popBody();
            } else if (headCl instanceof JCTree.JCPatternCaseLabel pcl) {
                boolean isMultiLabel = c.labels.size() > 1;

                pushBody(pcl, caseLabelType);

                Value localTarget = stack.block.parameters().get(0);
                final Value localResult;
                if (c.guard != null) {
                    List<Body.Builder> clBodies = new ArrayList<>();

                    if (isMultiLabel) {
                        // push a body for or-ing the patterns
                        pushBody(pcl, CoreType.functionType(JavaType.BOOLEAN));
                    }

                    for (JCCaseLabel l : c.labels) {
                        JCTree.JCPatternCaseLabel pat = (JCTree.JCPatternCaseLabel)l;
                        clBodies.add(scanPatternAsBody(pat.pat, localTarget));
                    }

                    if (isMultiLabel) {
                        // or the pattern bodies and replace clBodies with a single body
                        Value patternOrResult = append(JavaOp.conditionalOr(clBodies));
                        append(CoreOp.core_yield(patternOrResult));
                        clBodies.clear();
                        clBodies.add(stack.body);
                        popBody();
                    }

                    pushBody(c.guard, CoreType.functionType(JavaType.BOOLEAN));
                    append(CoreOp.core_yield(toValue(c.guard, syms.booleanType)));
                    clBodies.add(stack.body);
                    popBody();

                    localResult = append(JavaOp.conditionalAnd(clBodies));
                } else if (isMultiLabel) {
                    List<Body.Builder> clBodies = new ArrayList<>();
                    for (JCCaseLabel l : c.labels) {
                        JCTree.JCPatternCaseLabel pat = (JCTree.JCPatternCaseLabel)l;
                        clBodies.add(scanPatternAsBody(pat.pat, localTarget));
                    }
                    localResult = append(JavaOp.conditionalOr(clBodies));
                } else {
                    localTarget = boxIfNeeded(localTarget);
                    localResult = scanPattern(pcl.pat, localTarget);
                }
                // Yield the boolean result of the condition
                append(CoreOp.core_yield(localResult));
                body = stack.body;

                // Pop label
                popBody();
            } else if (headCl instanceof JCTree.JCConstantCaseLabel ccl) {
                pushBody(headCl, caseLabelType);

                Value localTarget = stack.block.parameters().get(0);
                final Value localResult;
                if (c.labels.size() == 1) {
                    if (TreeInfo.isNull(ccl.expr)) {
                        localResult = append(JavaOp.eq(localTarget, append(CoreOp.constant(localTarget.type(), null))));
                    } else {
                        localResult = processConstantLabel(localTarget, ccl);
                    }
                } else {
                    List<Body.Builder> clBodies = new ArrayList<>();
                    for (JCTree.JCCaseLabel cl : c.labels) {
                        ccl = (JCTree.JCConstantCaseLabel) cl;
                        pushBody(ccl, CoreType.functionType(JavaType.BOOLEAN));

                        final Value labelResult = processConstantLabel(localTarget, ccl);

                        append(CoreOp.core_yield(labelResult));
                        clBodies.add(stack.body);

                        // Pop label
                        popBody();
                    }

                    localResult = append(JavaOp.conditionalOr(clBodies));
                }

                append(CoreOp.core_yield(localResult));
                body = stack.body;

                // Pop labels
                popBody();
            } else {
                throw unreachable();
            }

            return body;
        }

        private Body.Builder visitCaseBody(JCTree tree, JCTree.JCCase c, Map<Symbol, JCVariableDecl> prevCaseVars, FunctionType caseBodyType, boolean isLastCase) {
            Body.Builder body = null;

            switch (c.caseKind) {
                case RULE -> {
                    pushBody(c.body, caseBodyType);

                    if (c.body instanceof JCTree.JCExpression e) {
                        Type yieldType = adaptBottom(tree.type);
                        Value bodyVal = toValue(e, yieldType);
                        append(CoreOp.core_yield(bodyVal));
                    } else if (c.body instanceof JCTree.JCStatement s) { // this includes Block
                        // Otherwise there is a yield statement
                        toValue(s);
                        appendTerminating(c.completesNormally ? CoreOp::core_yield : CoreOp::unreachable);
                    }
                    body = stack.body;

                    // Pop block
                    popBody();
                }
                case STATEMENT -> {
                    // @@@ Avoid nesting for a single block? Goes against "say what you see"
                    // boolean oneBlock = c.stats.size() == 1 && c.stats.head instanceof JCBlock;
                    pushBody(c, caseBodyType);

                    for (JCVariableDecl var : assignedIn(prevCaseVars, c.stats)) {
                        result = append(CoreOp.var(var.name.toString(), typeToCodeType(var.type)), generateLocation(var, false));
                        stack.localToOp.put(var.sym, result);
                    }

                    scan(c.stats);

                    appendTerminating(c.completesNormally
                            ? isLastCase ? CoreOp::core_yield : JavaOp::switchFallthroughOp
                            : CoreOp::unreachable);

                    body = stack.body;

                    // Pop block
                    popBody();
                }
            }
            return body;
        }

        private Set<JCVariableDecl> assignedIn(Map<Symbol, JCVariableDecl> vars, com.sun.tools.javac.util.List<JCStatement> stats) {
            final Set<JCVariableDecl> initVars = new LinkedHashSet<>();
            new TreeScanner() {
                @Override
                public void visitAssign(JCAssign tree) {
                    JCVariableDecl var = vars.get(TreeInfo.symbol(TreeInfo.skipParens(tree.lhs)));
                    if (var != null) {
                        initVars.add(var);
                    }
                    super.visitAssign(tree);
                }
                @Override
                public void visitLambda(JCLambda tree) {
                }
                @Override
                public void visitClassDef(JCClassDecl tree) {
                }
            }.scan(stats);
            return initVars;
        }

        @Override
        public void visitYield(JCTree.JCYield tree) {
            Type yieldType = adaptBottom(tree.target.type);
            Value retVal = toValue(tree.value, yieldType);
            result = append(JavaOp.java_yield(retVal));
        }

        @Override
        public void visitWhileLoop(JCTree.JCWhileLoop tree) {
            // @@@ Patterns
            JCTree.JCExpression cond = TreeInfo.skipParens(tree.cond);

            // Push while condition
            pushBody(cond, CoreType.functionType(JavaType.BOOLEAN));
            Value last = toValue(cond, syms.booleanType);
            // Yield the boolean result of the condition
            append(CoreOp.core_yield(last));
            Body.Builder condition = stack.body;

            // Pop while condition
            popBody();

            // Push while body
            pushBody(tree.body, CoreType.FUNCTION_TYPE_VOID);
            scan(tree.body);
            appendTerminating(JavaOp::continue_);
            Body.Builder body = stack.body;

            // Pop while body
            popBody();

            append(JavaOp.while_(condition, body));
            result = null;
        }

        @Override
        public void visitDoLoop(JCTree.JCDoWhileLoop tree) {
            // @@@ Patterns
            JCTree.JCExpression cond = TreeInfo.skipParens(tree.cond);

            // Push while body
            pushBody(tree.body, CoreType.FUNCTION_TYPE_VOID);
            scan(tree.body);
            appendTerminating(JavaOp::continue_);
            Body.Builder body = stack.body;

            // Pop while body
            popBody();

            // Push while condition
            pushBody(cond, CoreType.functionType(JavaType.BOOLEAN));
            Value last = toValue(cond, syms.booleanType);
            // Yield the boolean result of the condition
            append(CoreOp.core_yield(last));
            Body.Builder condition = stack.body;

            // Pop while condition
            popBody();

            append(JavaOp.doWhile(body, condition));
            result = null;
        }

        @Override
        public void visitForeachLoop(JCTree.JCEnhancedForLoop tree) {
            // Push expression
            pushBody(tree.expr, CoreType.functionType(typeToCodeType(tree.expr.type)));
            Value last = toValue(tree.expr);
            // Yield the Iterable result of the expression
            append(CoreOp.core_yield(last));
            Body.Builder expression = stack.body;

            // Pop expression
            popBody();

            JCVariableDecl var = tree.getVariable();
            VarType varEType = CoreType.varType(typeToCodeType(var.type));

            // Push init
            // @@@ When lhs assignment is a pattern we embed the pattern match into the init body and
            // return the bound variables
            Type exprType = types.cvarUpperBound(tree.expr.type);
            Type elemtype = types.elemtype(exprType); // perhaps expr is an array?
            if (elemtype == null) {
                Type iterableType = types.asSuper(tree.expr.type, syms.iterableType.tsym);
                com.sun.tools.javac.util.List<Type> iterableParams = iterableType.allparams();
                elemtype = iterableParams.isEmpty()
                        ? syms.objectType
                        : types.wildUpperBound(iterableParams.head);
            }
            pushBody(var, CoreType.functionType(varEType, typeToCodeType(elemtype)));
            var initVarExpr = convert(stack.block.parameters().get(0), var.type);
            Op.Result varEResult = append(CoreOp.var(var.name.toString(), initVarExpr));
            append(CoreOp.core_yield(varEResult));
            Body.Builder init = stack.body;
            // Pop init
            popBody();

            // Push body
            pushBody(tree.body, CoreType.functionType(JavaType.VOID, varEType));
            stack.localToOp.put(var.sym, stack.block.parameters().get(0));

            scan(tree.body);
            appendTerminating(JavaOp::continue_);
            Body.Builder body = stack.body;
            // Pop body
            popBody();

            append(JavaOp.enhancedFor(expression, init, body));
            result = null;
        }

        @Override
        public void visitForLoop(JCTree.JCForLoop tree) {
            class VarDefScanner extends FilterScanner {
                final List<JCVariableDecl> decls;

                public VarDefScanner() {
                    super(Set.of(Tag.VARDEF));
                    this.decls = new ArrayList<>();
                }

                @Override
                public void visitVarDef(JCVariableDecl tree) {
                    // only non-constants enter the loop's variable state
                    if (tree.sym.getConstantValue() == null) decls.add(tree);
                }

                void mapVarsToBlockArguments() {
                    for (int i = 0; i < decls.size(); i++) {
                        stack.localToOp.put(decls.get(i).sym, stack.block.parameters().get(i));
                    }
                }

                List<VarType> varTypes() {
                    return decls.stream()
                            .map(t -> CoreType.varType(typeToCodeType(t.type)))
                            .toList();
                }

                List<Value> varValues() {
                    return decls.stream()
                            .map(t -> stack.localToOp.get(t.sym))
                            .toList();
                }
            }

            // Scan local variable declarations
            VarDefScanner vds = new VarDefScanner();
            vds.scan(tree.init);
            List<VarType> varTypes = vds.varTypes();

            // Push init
            if (varTypes.size() > 1) {
                pushBody(null, CoreType.functionType(CoreType.tupleType(varTypes)));
                scan(tree.init);

                // Capture all local variable declarations in tuple
                append(CoreOp.core_yield(append(CoreOp.tuple(vds.varValues()))));
            } else if (varTypes.size() == 1) {
                pushBody(null, CoreType.functionType(varTypes.get(0)));
                scan(tree.init);

                append(CoreOp.core_yield(vds.varValues().get(0)));
            } else {
                pushBody(null, CoreType.FUNCTION_TYPE_VOID);
                scan(tree.init);

                append(CoreOp.core_yield());
            }
            Body.Builder init = stack.body;

            // Pop init
            popBody();

            // Push cond
            pushBody(tree.cond, CoreType.functionType(JavaType.BOOLEAN, varTypes));
            if (tree.cond != null) {
                vds.mapVarsToBlockArguments();

                Value last = toValue(tree.cond, syms.booleanType);
                // Yield the boolean result of the condition
                append(CoreOp.core_yield(last));
            } else {
                append(CoreOp.core_yield(append(CoreOp.constant(JavaType.BOOLEAN, true))));
            }
            Body.Builder cond = stack.body;

            // Pop cond
            popBody();

            // Push update
            // @@@ tree.step is a List<JCStatement>
            pushBody(null, CoreType.functionType(JavaType.VOID, varTypes));
            if (!tree.step.isEmpty()) {
                vds.mapVarsToBlockArguments();

                scan(tree.step);
            }
            append(CoreOp.core_yield());
            Body.Builder update = stack.body;

            // Pop update
            popBody();

            // Push body
            pushBody(tree.body, CoreType.functionType(JavaType.VOID, varTypes));
            if (tree.body != null) {
                vds.mapVarsToBlockArguments();

                scan(tree.body);
            }
            appendTerminating(JavaOp::continue_);
            Body.Builder body = stack.body;

            // Pop update
            popBody();

            append(JavaOp.for_(init, cond, update, body));
            result = null;
        }

        @Override
        public void visitConditional(JCTree.JCConditional tree) {
            JCTree.JCExpression cond = TreeInfo.skipParens(tree.cond);

            // Push condition
            pushBody(cond,
                    CoreType.functionType(JavaType.BOOLEAN));
            Value condVal = toValue(cond, syms.booleanType);
            // Yield the boolean result of the condition
            append(CoreOp.core_yield(condVal));
            Body.Builder predicateBody = stack.body;

            // Pop condition
            popBody();

            JCTree.JCExpression truepart = TreeInfo.skipParens(tree.truepart);

            Type condType = adaptBottom(tree.type);

            // Push true body
            pushBody(truepart,
                    CoreType.functionType(typeToCodeType(condType)));

            Value trueVal = toValue(truepart, condType);
            // Yield the result
            append(CoreOp.core_yield(trueVal));
            Body.Builder trueBody = stack.body;

            // Pop true body
            popBody();

            JCTree.JCExpression falsepart = TreeInfo.skipParens(tree.falsepart);

            // Push false body
            pushBody(falsepart,
                    CoreType.functionType(typeToCodeType(condType)));

            Value falseVal = toValue(falsepart, condType);
            // Yield the result
            append(CoreOp.core_yield(falseVal));
            Body.Builder falseBody = stack.body;

            // Pop false body
            popBody();

            result = append(JavaOp.conditionalExpression(typeToCodeType(condType), predicateBody, trueBody, falseBody));
        }

        private Type adaptBottom(Type type) {
            return type.hasTag(BOT) ?
                    (pt.hasTag(NONE) ? syms.objectType : pt) :
                    type;
        }

        @Override
        public void visitAssert(JCAssert tree) {
            // assert <cond:body1> [detail:body2]

            List<Body.Builder> bodies = new ArrayList<>();
            JCTree.JCExpression cond = TreeInfo.skipParens(tree.cond);

            // Push condition
            pushBody(cond,
                    CoreType.functionType(JavaType.BOOLEAN));
            Value condVal = toValue(cond, syms.booleanType);

            // Yield the boolean result of the condition
            append(CoreOp.core_yield(condVal));
            bodies.add(stack.body);

            // Pop condition
            popBody();

            if (tree.detail != null) {
                JCTree.JCExpression detail = TreeInfo.skipParens(tree.detail);

                pushBody(detail,
                        CoreType.functionType(typeToCodeType(tree.detail.type)));
                Value detailVal = toValue(detail);

                append(CoreOp.core_yield(detailVal));
                bodies.add(stack.body);

                //Pop detail
                popBody();
            }

            result = append(JavaOp.assert_(bodies));

        }

        @Override
        public void visitBlock(JCTree.JCBlock tree) {
            if (stack.tree == tree) {
                // Block is associated with the visit of a parent structure
                scan(tree.stats);
            } else {
                // Otherwise, independent block structure
                // Push block
                pushBody(tree, CoreType.FUNCTION_TYPE_VOID);
                scan(tree.stats);
                appendTerminating(CoreOp::core_yield);
                Body.Builder body = stack.body;

                // Pop block
                popBody();

                append(JavaOp.block(body));
            }
            result = null;
        }

        @Override
        public void visitSynchronized(JCTree.JCSynchronized tree) {
            // Push expr
            pushBody(tree.lock, CoreType.functionType(typeToCodeType(tree.lock.type)));
            Value last = toValue(tree.lock);
            append(CoreOp.core_yield(last));
            Body.Builder expr = stack.body;

            // Pop expr
            popBody();

            // Push body block
            pushBody(tree.body, CoreType.FUNCTION_TYPE_VOID);
            // Scan body block statements
            scan(tree.body.stats);
            appendTerminating(CoreOp::core_yield);
            Body.Builder blockBody = stack.body;

            // Pop body block
            popBody();

            append(JavaOp.synchronized_(expr, blockBody));
        }

        @Override
        public void visitLabelled(JCTree.JCLabeledStatement tree) {
            // Push block
            pushBody(tree, CoreType.FUNCTION_TYPE_VOID);
            // Create constant for label
            String labelName = tree.label.toString();
            Op.Result label = append(CoreOp.constant(JavaType.J_L_STRING, labelName));
            // Set label on body stack
            stack.setLabel(labelName, label);
            scan(tree.body);
            appendTerminating(CoreOp::core_yield);
            Body.Builder body = stack.body;

            // Pop block
            popBody();

            result = append(JavaOp.labeled(body));
        }

        @Override
        public void visitTry(JCTree.JCTry tree) {
            List<Symbol> rVariableDecls = new ArrayList<>();
            List<CodeType> rTypes = new ArrayList<>();
            List<Body.Builder> resources = new ArrayList<>();
            if (!tree.resources.isEmpty()) {
                // Resources bodies return the resource variables/values in order of declaration
                for (JCTree resource : tree.resources) {
                    CodeType rType;
                    if (resource instanceof JCVariableDecl vdecl) {
                        rType = CoreType.varType(typeToCodeType(vdecl.type));
                    } else {
                        rType = typeToCodeType(resource.type);
                    }

                    // Push resources body
                    pushBody(null, CoreType.functionType(rType, rTypes));
                    for (int i = 0; i < rVariableDecls.size(); i++) {
                        Symbol rVariableDecl = rVariableDecls.get(i);
                        if (rVariableDecl != null) {
                            stack.localToOp.put(rVariableDecl, stack.block.parameters().get(i));
                        }
                    }

                    if (resource instanceof JCTree.JCExpression e) {
                        append(CoreOp.core_yield(toValue(e)));
                    } else if (resource instanceof JCTree.JCStatement s) {
                        append(CoreOp.core_yield(toValue(s)));
                    }

                    resources.add(stack.body);

                    // Pop resources body
                    popBody();

                    // Null entries preserve positions for resource expressions, which have no variable declaration.
                    rVariableDecls.add(resource instanceof JCVariableDecl vdecl ? vdecl.sym : null);
                    rTypes.add(rType);
                }
            }

            // Push body
            // Try body accepts the resource variables (in order of declaration).
            pushBody(tree.body, CoreType.functionType(JavaType.VOID, rTypes));
            for (int i = 0; i < rVariableDecls.size(); i++) {
                stack.localToOp.put(rVariableDecls.get(i), stack.block.parameters().get(i));
            }
            scan(tree.body);
            appendTerminating(CoreOp::core_yield);
            Body.Builder body = stack.body;

            // Pop block
            popBody();

            List<CodeType> catchTypes = new ArrayList<>();
            List<Body.Builder> catchers = new ArrayList<>();
            for (JCTree.JCCatch catcher : tree.catchers) {

                catchTypes.add(TreeInfo.isMultiCatch(catcher)
                        ? CoreType.tupleType(((JCTree.JCTypeUnion) catcher.param.vartype).alternatives.stream()
                                .map(a -> typeToCodeType(a.type)).toList())
                        : typeToCodeType(catcher.param.vartype.type));

                // Push body
                pushBody(catcher.body, CoreType.functionType(JavaType.VOID, typeToCodeType(catcher.param.type)));
                Op.Result exVariable = append(CoreOp.var(
                        catcher.param.name.toString(),
                        stack.block.parameters().get(0)));
                stack.localToOp.put(catcher.param.sym, exVariable);
                scan(catcher.body);
                appendTerminating(CoreOp::core_yield);
                catchers.add(stack.body);

                // Pop block
                popBody();
            }

            Body.Builder finalizer;
            if (tree.finalizer != null) {
                // Push body
                pushBody(tree.finalizer, CoreType.FUNCTION_TYPE_VOID);
                scan(tree.finalizer);
                appendTerminating(CoreOp::core_yield);
                finalizer = stack.body;

                // Pop block
                popBody();
            }
            else {
                finalizer = null;
            }

            result = append(JavaOp.try_(resources, body, catchTypes, catchers, finalizer));
        }

        @Override
        public void visitUnary(JCTree.JCUnary tree) {
            Tag tag = tree.getTag();
            switch (tag) {
                case POSTINC, POSTDEC, PREINC, PREDEC -> {
                    // Capture applying rhs and operation
                    Function<Value, Value> scanRhs = (lhs) -> {
                        // arithmetic operators are all of kind (T, T)T
                        Type opType = tree.operator.type.getReturnType();
                        if (!opType.hasTag(INT) &&
                                opType.getTag().isSubRangeOf(INT)) {
                            // unary ++/-- can use sub-int operator types,
                            // which doesn't make sense for the model
                            opType = syms.intType;
                        }

                        // We first convert LHS, then process RHS
                        // While JLS doesn't require this, javac generates bytecode this way
                        Value lhsConv = convert(lhs, opType);
                        Value one = append(numericOneValue(opType));

                        Value lhsPlusOne = (tag == Tag.PREINC || tag ==  Tag.POSTINC) ?
                            append(JavaOp.add(lhsConv, one)) :
                            append(JavaOp.sub(lhsConv, one));
                        lhsPlusOne = convert(lhsPlusOne, tree.type);

                        // Assign expression result
                        result = (tag == Tag.POSTINC || tag == Tag.POSTDEC) ?
                                lhs : lhsPlusOne;
                        return lhsPlusOne;
                    };

                    applyCompoundAssign(tree.arg, scanRhs);
                }
                case NEG -> {
                    Value rhs = toValue(tree.arg, tree.type);
                    result = append(JavaOp.neg(rhs));
                }
                case NOT -> {
                    Value rhs = toValue(tree.arg, tree.type);
                    result = append(JavaOp.not(rhs));
                }
                case COMPL -> {
                    Value rhs = toValue(tree.arg, tree.type);
                    result = append(JavaOp.compl(rhs));
                }
                case POS -> {
                    Value rhs = toValue(tree.arg, tree.type);
                    result = append(JavaOp.pos(rhs));
                }
                case NULLCHK -> {
                    result = toValue(tree.arg, tree.type);
                    MethodRef ref = MethodRef.method(Objects.class, "requireNonNull", Object.class, Object.class);
                    append(JavaOp.invoke(JavaOp.InvokeOp.InvokeKind.STATIC, false, JavaType.J_L_OBJECT, ref, result));
                }
                default -> throw unreachable();
            }
        }

        @Override
        public void visitBinary(JCBinary tree) {
            Tag tag = tree.getTag();
            if (tag == Tag.AND || tag == Tag.OR) {
                // Logical operations
                // @@@ Flatten nested sequences

                // Push lhs
                pushBody(tree.lhs, CoreType.functionType(JavaType.BOOLEAN));
                Value lhs = toValue(tree.lhs, syms.booleanType);
                // Yield the boolean result of the condition
                append(CoreOp.core_yield(lhs));
                Body.Builder bodyLhs = stack.body;

                // Pop lhs
                popBody();

                // Push rhs
                pushBody(tree.rhs, CoreType.functionType(JavaType.BOOLEAN));
                Value rhs = toValue(tree.rhs, syms.booleanType);
                // Yield the boolean result of the condition
                append(CoreOp.core_yield(rhs));
                Body.Builder bodyRhs = stack.body;

                // Pop lhs
                popBody();

                List<Body.Builder> bodies = List.of(bodyLhs, bodyRhs);
                result = append(tag == Tag.AND
                        ? JavaOp.conditionalAnd(bodies)
                        : JavaOp.conditionalOr(bodies));
            } else if (tag == Tag.PLUS && tree.operator.opcode == ByteCodes.string_add) {
                //Ignore the operator and query both subexpressions for their type with concats
                Type lhsType = tree.lhs.type;
                Type rhsType = tree.rhs.type;

                Value lhs = toValue(tree.lhs, lhsType.hasTag(BOT) ? syms.stringType : lhsType);
                Value rhs = toValue(tree.rhs, rhsType.hasTag(BOT) ? syms.stringType : rhsType);

                result = append(tree.type.constValue() instanceof String constant
                        // Preserve interned String identity
                        ? CoreOp.constant(JavaType.J_L_STRING, constant)
                        : JavaOp.concat(lhs, rhs));
            }
            else {
                Type lhsType = tree.operator.type.getParameterTypes().head;
                Type rhsType = tree.operator.type.getParameterTypes().tail.head;
                Value lhs = toValue(tree.lhs, lhsType);
                Value rhs = toValue(tree.rhs, rhsType);

                result = switch (tag) {
                    // Arithmetic operations
                    case PLUS -> append(JavaOp.add(lhs, rhs));
                    case MINUS -> append(JavaOp.sub(lhs, rhs));
                    case MUL -> append(JavaOp.mul(lhs, rhs));
                    case DIV -> append(JavaOp.div(lhs, rhs));
                    case MOD -> append(JavaOp.mod(lhs, rhs));

                    // Test operations
                    case EQ -> append(JavaOp.eq(lhs, rhs));
                    case NE -> append(JavaOp.neq(lhs, rhs));
                    //
                    case LT -> append(JavaOp.lt(lhs, rhs));
                    case LE -> append(JavaOp.le(lhs, rhs));
                    case GT -> append(JavaOp.gt(lhs, rhs));
                    case GE -> append(JavaOp.ge(lhs, rhs));

                    // Bitwise operations (including their boolean variants)
                    case BITOR -> append(JavaOp.or(lhs, rhs));
                    case BITAND -> append(JavaOp.and(lhs, rhs));
                    case BITXOR -> append(JavaOp.xor(lhs, rhs));

                    // Shift operations
                    case SL -> append(JavaOp.lshl(lhs, rhs));
                    case SR -> append(JavaOp.ashr(lhs, rhs));
                    case USR -> append(JavaOp.lshr(lhs, rhs));

                    default -> throw unreachable();
                };
            }
        }

        @Override
        public void visitLiteral(JCLiteral tree) {
            Object value = switch (tree.type.getTag()) {
                case BOOLEAN -> tree.value instanceof Integer i && i == 1;
                case CHAR -> (char) (int) tree.value;
                default -> tree.value;
            };
            Type constantType = adaptBottom(tree.type);
            result = append(CoreOp.constant(typeToCodeType(constantType), value));
        }

        @Override
        public void visitReturn(JCReturn tree) {
            Value retVal = toValue(tree.expr, bodyTarget);
            if (retVal == null) {
                result = append(CoreOp.return_());
            } else {
                result = append(CoreOp.return_(retVal));
            }
        }

        @Override
        public void visitThrow(JCTree.JCThrow tree) {
            Value throwVal = toValue(tree.expr);
            result = append(JavaOp.throw_(throwVal));
        }

        @Override
        public void visitBreak(JCTree.JCBreak tree) {
            Value label = tree.label != null
                    ? getLabel(tree.label.toString())
                    : null;
            result = append(JavaOp.break_(label));
        }

        @Override
        public void visitContinue(JCTree.JCContinue tree) {
            Value label = tree.label != null
                    ? getLabel(tree.label.toString())
                    : null;
            result = append(JavaOp.continue_(label));
        }

        @Override
        public void visitClassDef(JCClassDecl tree) {
            computeCapturesIfNeeded(tree);
        }

        AssertionError unreachable() {
            return new AssertionError("Should not reach here!");
        }

        CoreOp.FuncOp scanMethod(JCBlock body) {
            scan(body, ReflectMethods.this.currentNode());
            appendReturnOrUnreachable(body);
            MethodRef sourceRef = symbolToMethodRef(((JCMethodDecl) tree).sym);
            CoreOp.FuncOp func = CoreOp.func(sourceRef, stack.body);
            func.setLocation(generateLocation(tree, true));
            return func;
        }

        CoreOp.FuncOp scanMethod() {
            return scanMethod(((JCMethodDecl)tree).body);
        }

        CoreOp.FuncOp scanLambda() {
            scan(tree, ReflectMethods.this.prevNode());
            // Return the quoted result
            append(CoreOp.return_(result));
            return CoreOp.func(name.toString(), stack.body);
        }

        Op defaultValue(Type t) {
            return switch (t.getTag()) {
                case BYTE, SHORT, INT -> CoreOp.constant(JavaType.INT, 0);
                case CHAR -> CoreOp.constant(typeToCodeType(t), (char)0);
                case BOOLEAN -> CoreOp.constant(typeToCodeType(t), false);
                case FLOAT -> CoreOp.constant(typeToCodeType(t), 0f);
                case LONG -> CoreOp.constant(typeToCodeType(t), 0L);
                case DOUBLE -> CoreOp.constant(typeToCodeType(t), 0d);
                default -> CoreOp.constant(typeToCodeType(t), null);
            };
        }

        Op numericOneValue(Type t) {
            return switch (t.getTag()) {
                case BYTE, SHORT, INT -> CoreOp.constant(JavaType.INT, 1);
                case CHAR -> CoreOp.constant(typeToCodeType(t), (char)1);
                case FLOAT -> CoreOp.constant(typeToCodeType(t), 1f);
                case LONG -> CoreOp.constant(typeToCodeType(t), 1L);
                case DOUBLE -> CoreOp.constant(typeToCodeType(t), 1d);
                default -> throw new UnsupportedOperationException(t.toString());
            };
        }
    }

    boolean isReflectable(JCMethodDecl tree) {
        return codeReflectionEnabled ||
                (tree.body != null &&
                (reflectAll || tree.sym.attribute(crSyms.codeReflectionType.tsym) != null));
    }

    boolean isReflectable(JCFunctionalExpression expr) {
        return reflectAll || codeReflectionEnabled ||
                (prevNode() instanceof JCTypeCast castTree && isReflectable(castTree.clazz.type));
    }

    boolean isReflectable(Type target) {
        if (target.isCompound()) {
            return ((IntersectionClassType)target).getComponents().stream()
                    .anyMatch(this::isReflectable);
        } else {
            return target.getAnnotationMirrors().stream()
                    .anyMatch(tc -> tc.type.tsym == crSyms.codeReflectionType.tsym);
        }
    }

    /*
     * Converts a method reference which cannot be used directly into a lambda.
     * This code has been derived from LambdaToMethod::MemberReferenceToLambda. The main
     * difference is that, while that code concerns with translation strategy, boxing
     * conversion and type erasure, this version does not and, as such, can remain
     * at a higher level. Note that this code needs to create a synthetic variable
     * declaration in case of a bounded method reference whose receiver expression
     * is other than 'this'/'super' (this is done to prevent the receiver expression
     * from being computed twice).
     */
    private class MemberReferenceToLambda {

        private final JCMemberReference tree;
        private final Symbol owner;
        private final ListBuffer<JCExpression> args = new ListBuffer<>();
        private final ListBuffer<JCVariableDecl> params = new ListBuffer<>();
        private JCVariableDecl receiverVar = null;

        MemberReferenceToLambda(JCMemberReference tree, Symbol currentClass) {
            this.tree = tree;
            this.owner = new MethodSymbol(0, names.lambda, tree.target, currentClass);
            if (tree.kind == ReferenceKind.BOUND && !TreeInfo.isThisQualifier(tree.getQualifierExpression())) {
                // true bound method reference, hoist receiver expression out
                Type recvType = tree.getQualifierExpression().type;
                if (types.skipTypeVars(recvType, false).isCompound()) {
                    Type erasedRecvType = types.erasure(recvType);
                    Symbol sym = types.isSubtype(erasedRecvType, types.erasure(tree.sym.owner.type))
                            ? erasedRecvType.tsym
                            : tree.sym.owner;
                    recvType = types.asSuper(recvType, sym);
                }
                VarSymbol vsym = makeSyntheticVar("rec$", recvType);
                receiverVar = make.VarDef(vsym, attr.makeNullCheck(tree.getQualifierExpression()));
            }
        }

        JCVariableDecl receiverVar() {
            return receiverVar;
        }

        JCLambda lambda() {
            int prevPos = make.pos;
            try {
                make.at(tree);

                //body generation - this can be either a method call or a
                //new instance creation expression, depending on the member reference kind
                VarSymbol rcvr = addParametersReturnReceiver();
                JCExpression expr = (tree.getMode() == ReferenceMode.INVOKE)
                        ? expressionInvoke(rcvr)
                        : expressionNew();

                JCLambda slam = make.Lambda(params.toList(), expr);
                slam.target = tree.target;
                slam.type = tree.type;
                slam.pos = tree.pos;
                return slam;
            } finally {
                make.at(prevPos);
            }
        }

        /**
         * Generate the parameter list for the converted member reference.
         *
         * @return The receiver variable symbol, if any
         */
        VarSymbol addParametersReturnReceiver() {
            com.sun.tools.javac.util.List<Type> descPTypes = tree.getDescriptorType(types).getParameterTypes();
            VarSymbol receiverParam = null;
            switch (tree.kind) {
                case BOUND:
                    if (receiverVar != null) {
                        receiverParam = receiverVar.sym;
                    }
                    break;
                case UNBOUND:
                    // The receiver is the first parameter, extract it and
                    // adjust the SAM and unerased type lists accordingly
                    receiverParam = addParameter("rec$", descPTypes.head, false);
                    descPTypes = descPTypes.tail;
                    break;
            }
            for (int i = 0; descPTypes.nonEmpty(); ++i) {
                // By default use the implementation method parameter type
                Type parmType = descPTypes.head;
                addParameter("x$" + i, parmType, true);

                // Advance to the next parameter
                descPTypes = descPTypes.tail;
            }

            return receiverParam;
        }

        /**
         * determine the receiver of the method call - the receiver can
         * be a type qualifier, the synthetic receiver parameter or 'super'.
         */
        private JCExpression expressionInvoke(VarSymbol receiverParam) {
            JCExpression qualifier = receiverParam != null ?
                    make.at(tree.pos).Ident(receiverParam) :
                    tree.getQualifierExpression();

            //create the qualifier expression
            JCFieldAccess select = make.Select(qualifier, tree.sym.name);
            select.sym = tree.sym;
            select.type = tree.referentType;

            //create the method call expression
            JCMethodInvocation apply = make.Apply(com.sun.tools.javac.util.List.nil(), select, args.toList()).
                    setType(tree.referentType.getReturnType());

            apply.varargsElement = tree.varargsElement;
            return apply;
        }

        /**
         * Lambda body to use for a 'new'.
         */
        private JCExpression expressionNew() {
            Type expectedType = tree.referentType.getReturnType().hasTag(TypeTag.VOID) ?
                    tree.expr.type : tree.referentType.getReturnType();
            if (tree.kind == ReferenceKind.ARRAY_CTOR) {
                //create the array creation expression
                JCNewArray newArr = make.NewArray(
                        make.Type(types.elemtype(expectedType)),
                        com.sun.tools.javac.util.List.of(make.Ident(params.first())),
                        null);
                newArr.type = tree.getQualifierExpression().type;
                return newArr;
            } else {
                //create the instance creation expression
                //note that method reference syntax does not allow an explicit
                //enclosing class (so the enclosing class is null)
                // but this may need to be patched up later with the proxy for the outer this
                JCExpression newType = make.Type(types.erasure(expectedType));
                if (expectedType.tsym.type.getTypeArguments().nonEmpty()) {
                    newType = make.TypeApply(newType, com.sun.tools.javac.util.List.nil());
                }
                JCNewClass newClass = make.NewClass(null,
                        com.sun.tools.javac.util.List.nil(),
                        newType,
                        args.toList(),
                        null);
                newClass.constructor = tree.sym;
                newClass.constructorType = tree.referentType;
                newClass.type = expectedType;
                newClass.varargsElement = tree.varargsElement;
                return newClass;
            }
        }

        private VarSymbol makeSyntheticVar(String name, Type type) {
            VarSymbol vsym = new VarSymbol(PARAMETER | SYNTHETIC, names.fromString(name), type, owner);
            vsym.pos = tree.pos;
            return vsym;
        }

        private VarSymbol addParameter(String name, Type type, boolean genArg) {
            VarSymbol vsym = makeSyntheticVar(name, type);
            params.append(make.VarDef(vsym, null));
            if (genArg) {
                args.append(make.Ident(vsym));
            }
            return vsym;
        }
    }

    static class JCReflectMethodsClassDecl extends JCClassDecl {

        SequencedMap<Op, Name> ops;

        JCReflectMethodsClassDecl(JCClassDecl cls, SequencedMap<Op, Name> ops) {
            super(cls.mods, cls.name, cls.typarams, cls.extending, cls.implementing, cls.permitting, cls.defs, cls.sym);
            this.pos = cls.pos;
            this.type = cls.type;
            this.ops = ops;
        }
    }

    public static class Provider implements CodeReflectionTransformer {
        @Override
        public JCTree translateTopLevelClass(Context context, JCTree tree, TreeMaker make) {
            return ReflectMethods.instance(context).translateTopLevelClass(tree, make);
        }

        @Override
        public void genCode(Context context, JCClassDecl cdef) throws IOException {
            if (cdef instanceof JCReflectMethodsClassDecl rmcdef) {
                ClassSymbol codeModelsClassSym = new ClassSymbol(IDENTITY_TYPE | STATIC, Names.instance(context).fromString("$CM"), cdef.sym);
                cdef.sym.members().enter(codeModelsClassSym);

                JavaFileManager fileManager = context.get(JavaFileManager.class);
                JavaFileManager.Location outLocn;
                if (fileManager.hasLocation(StandardLocation.MODULE_SOURCE_PATH)) {
                    outLocn = fileManager.getLocationForModule(StandardLocation.CLASS_OUTPUT, cdef.sym.packge().modle.name.toString());
                } else {
                    outLocn = StandardLocation.CLASS_OUTPUT;
                }
                String className = codeModelsClassSym.flatName().toString();
                ClassDesc classDesc = ClassDesc.of(className);
                JavaFileObject outFile = fileManager.getJavaFileForOutput(outLocn, className, JavaFileObject.Kind.CLASS, cdef.sym.sourcefile);
                ClassDesc hostClass = ClassDesc.of(cdef.sym.flatName().toString());

                MethodType getterType = CodeReflectionSymbols.instance(context).opGetterType;
                TreeMaker make = TreeMaker.instance(context).forToplevel(null).at(cdef.pos());
                var getters = new ListBuffer<JCTree>();
                var ops = new LinkedHashMap<String, Op>();
                for (var op : rmcdef.ops.sequencedEntrySet()) {
                    if (ops.putIfAbsent(op.getValue().toString(), op.getKey()) == null) {
                        var ms = new MethodSymbol(PRIVATE | STATIC | SYNTHETIC, op.getValue(), getterType, rmcdef.sym);
                        getters.add(make.MethodDef(ms, make.Block(0, com.sun.tools.javac.util.List.of(
                                make.Return(make.App(make.Ident(
                                        new MethodSymbol(PRIVATE | STATIC | SYNTHETIC, op.getValue(), getterType, codeModelsClassSym))))))));
                        rmcdef.sym.members().enter(ms);
                    }
                }
                rmcdef.defs = rmcdef.defs.appendList(getters.toList());

                CoreOp.ModuleOp module = OpBuilder.createBuilderFunctions(
                        ops,
                        b -> b.add(JavaOp.fieldLoad(
                                FieldRef.field(JavaOp.class, "JAVA_DIALECT_FACTORY", DialectFactory.class))));
                byte[] data = BytecodeGenerator.generateClassData(MethodHandles.lookup(), classDesc, module);
                // inject InnerClassesAttribute and NestHostAttribute
                var clm = ClassFile.of().parse(data);
                data = ClassFile.of().transformClass(clm, ClassTransform.endHandler(clb ->
                        clb.with(InnerClassesAttribute.of(InnerClassInfo.of(classDesc,
                                                                            Optional.of(hostClass),
                                                                            Optional.of(codeModelsClassSym.name.toString()),
                                                                            ClassFile.ACC_STATIC)))
                           .with(NestHostAttribute.of(hostClass))));
                try (OutputStream out = outFile.openOutputStream()) {
                    out.write(data);
                }
            }
        }
    }

    // type and ref conversion utils

    JavaType symbolToErasedDesc(Symbol s) {
        return typeToCodeType(s.erasure(types));
    }

    JavaType typeToCodeType(Type t) {
        Assert.check(!t.hasTag(METHOD));
        t = asDenotable(t);
        return switch (t.getTag()) {
            case VOID -> JavaType.VOID;
            case CHAR -> JavaType.CHAR;
            case BOOLEAN -> JavaType.BOOLEAN;
            case BYTE -> JavaType.BYTE;
            case SHORT -> JavaType.SHORT;
            case INT -> JavaType.INT;
            case FLOAT -> JavaType.FLOAT;
            case LONG -> JavaType.LONG;
            case DOUBLE -> JavaType.DOUBLE;
            case ARRAY -> {
                Type et = ((ArrayType)t).elemtype;
                yield JavaType.array(typeToCodeType(et));
            }
            case WILDCARD -> {
                Type.WildcardType wt = (Type.WildcardType)t;
                yield wt.isUnbound() ?
                        JavaType.wildcard() :
                        JavaType.wildcard(wt.isExtendsBound() ? BoundKind.EXTENDS : BoundKind.SUPER, typeToCodeType(wt.type));
            }
            case TYPEVAR -> {
                Type ub = t.getUpperBound();
                if (ub.contains(t)) {
                    // @@@ stop infinite recursion, ex: <E extends Enum<E>>
                    ub = types.erasure(ub);
                }
                yield t.tsym.owner.kind == Kind.MTH ?
                    JavaType.typeVar(t.tsym.name.toString(), symbolToErasedMethodRef(t.tsym.owner),
                            typeToCodeType(ub)) :
                    JavaType.typeVar(t.tsym.name.toString(),
                            (jdk.incubator.code.dialect.java.ClassType)symbolToErasedDesc(t.tsym.owner),
                            typeToCodeType(ub));
            }
            case CLASS -> {
                Assert.check(!t.isIntersection() && !t.isUnion());
                JavaType typ;
                if (t.getEnclosingType() != Type.noType) {
                    Name innerName = t.tsym.flatName().subName(t.getEnclosingType().tsym.flatName().length() + 1);
                    typ = JavaType.qualified(typeToCodeType(t.getEnclosingType()), innerName.toString());
                } else {
                    typ = JavaType.type(ClassDesc.of(t.tsym.flatName().toString()));
                }

                List<JavaType> typeArguments;
                if (t.getTypeArguments().nonEmpty()) {
                    typeArguments = new ArrayList<>();
                    for (Type ta : t.getTypeArguments()) {
                        typeArguments.add(typeToCodeType(ta));
                    }
                } else {
                    typeArguments = List.of();
                }

                // Use flat name to ensure demarcation of nested classes
                yield JavaType.parameterized(typ, typeArguments);
            }
            default -> throw new UnsupportedOperationException("Unsupported type: kind=" + t.getKind() + " type=" + t);
        };
    }

    Type codeTypeToType(CodeType jt) {
        return switch (jt) {
            case PrimitiveType pt when pt == JavaType.BOOLEAN -> syms.booleanType;
            case PrimitiveType pt when pt == JavaType.CHAR -> syms.charType;
            case PrimitiveType pt when pt == JavaType.BYTE -> syms.byteType;
            case PrimitiveType pt when pt == JavaType.SHORT -> syms.shortType;
            case PrimitiveType pt when pt == JavaType.INT -> syms.intType;
            case PrimitiveType pt when pt == JavaType.LONG -> syms.longType;
            case PrimitiveType pt when pt == JavaType.FLOAT -> syms.floatType;
            case PrimitiveType pt when pt == JavaType.DOUBLE -> syms.doubleType;
            case ClassType ct when ct.hasTypeArguments() -> {
                Type enclosing = ct.enclosingType().map(this::codeTypeToType).orElse(Type.noType);
                com.sun.tools.javac.util.List<Type> typeArgs = com.sun.tools.javac.util.List.from(ct.typeArguments()).map(this::codeTypeToType);
                yield new Type.ClassType(enclosing, typeArgs, codeTypeToType(ct.rawType()).tsym);
            }
            case ClassType ct -> types.erasure(syms.enterClass(attrEnv().toplevel.modle, names.fromString(ct.toClassName())).type);
            case jdk.incubator.code.dialect.java.ArrayType at -> new Type.ArrayType(codeTypeToType(at.componentType()), syms.arrayClass);
            default -> Type.noType;
        };
    }

    Type symbolSiteType(Symbol s) {
        boolean isMember = s.owner == syms.predefClass ||
                s.isMemberOf(currentClassSym, types);
        return isMember ? currentClassSym.type : s.owner.type;
    }

    FieldRef symbolToErasedFieldRef(Symbol s, Type site) {
        // @@@ Made Gen::binaryQualifier public, duplicate logic?
        // Ensure correct qualifying class is used in the reference, see JLS 13.1
        // https://docs.oracle.com/javase/specs/jls/se20/html/jls-13.html#jls-13.1
        return symbolErasedFieldRef(gen.binaryQualifier(s, types.erasure(site)));
    }

    FieldRef symbolErasedFieldRef(Symbol s) {
        Type erasedType = s.erasure(types);
        return FieldRef.field(
                typeToCodeType(s.owner.erasure(types)),
                s.name.toString(),
                typeToCodeType(erasedType));
    }

    MethodRef symbolToErasedMethodRef(Symbol s, Type site) {
        // @@@ Made Gen::binaryQualifier public, duplicate logic?
        // Ensure correct qualifying class is used in the reference, see JLS 13.1
        // https://docs.oracle.com/javase/specs/jls/se20/html/jls-13.html#jls-13.1
        return symbolToErasedMethodRef(gen.binaryQualifier(s, types.erasure(site)));
    }

    MethodRef symbolToErasedMethodRef(Symbol s) {
        Type erasedType = s.erasure(types);
        return MethodRef.method(
                typeToCodeType(s.owner.erasure(types)),
                s.name.toString(),
                typeToCodeType(erasedType.getReturnType()),
                erasedType.getParameterTypes().stream().map(this::typeToCodeType).toArray(CodeType[]::new));
    }

    MethodRef symbolToMethodRef(Symbol sym) {
        return MethodRef.method(typeToCodeType(sym.owner.type),
                sym.name.toString(),
                typeToCodeType(sym.type.getReturnType()),
                sym.type.getParameterTypes().stream().map(ReflectMethods.this::typeToCodeType).toList());
    }

    FunctionType typeToFunctionType(Type t) {
        return CoreType.functionType(
                typeToCodeType(t.getReturnType()),
                t.getParameterTypes().stream().map(this::typeToCodeType).toArray(CodeType[]::new));
    }

    RecordTypeRef symbolToRecordTypeRef(Symbol.ClassSymbol s) {
        CodeType recordType = symbolToErasedDesc(s);
        List<RecordTypeRef.ComponentRef> components = s.getRecordComponents().stream()
                .map(rc ->
                        new RecordTypeRef.ComponentRef(symbolToErasedDesc(rc), rc.name.toString()))
                .toList();
        return RecordTypeRef.recordType(recordType, components);
    }

    Env<AttrContext> attrEnv() {
        return typeEnvs.get(currentClassSym);
    }

    Type asDenotable(Type t) {
        // The goal of this type mapping is to replace occurrences of intersection and union types
        // with fresh type variables with appropriate upper bounds. For instance, consider the generic type
        // Foo<A & B & C>. We need to:
        // 1. replace A & B & C with a fresh type variable, so this becomes Foo<#1>, #1 <: A
        // 2. add #1 to the set of type-variables to be projected
        // 3. run upward projection on Foo<#1>, which gives Foo<? extends A>
        // In other words, by replacing intersection types with fresh type variables we make sure that the output
        // of this method is a type that is fully denotable -- e.g. can be fully represented in terms of the
        // CodeType API.
        class DenotableProjection extends StructuralTypeMapping<Void> {
            final ListBuffer<Type> tvars = new ListBuffer<>();
            final Map<CapturedType, CapturedType> pendingCaptures = new HashMap<>();
            final Type t;

            DenotableProjection(Type t) {
                tvars.appendList(types.captures(t));
                this.t = t;
            }

            Type asDenotable() {
                return types.upward(apply(t), tvars.toList());
            }

            @Override
            public Type visitCapturedType(CapturedType t, Void _unused) {
                CapturedType newVar = pendingCaptures.get(t);
                if (newVar == null) {
                    newVar = addTypeVar(t.getUpperBound(), t.getLowerBound(), t.tsym.owner);
                    try {
                        pendingCaptures.put(t, newVar);
                        newVar.setUpperBound(apply(newVar.getUpperBound()));
                    } finally {
                        pendingCaptures.remove(t);
                    }
                    newVar.lower = apply(newVar.lower);
                }
                return newVar;
            }

            @Override
            public Type visitClassType(Type.ClassType t, Void unused) {
                if (t.isIntersection()) {
                    Type bound = visit(((IntersectionClassType) t).getExplicitComponents().head, null);
                    return addTypeVar(bound, syms.botType, t.tsym);
                } else if (t.isUnion()) {
                    Type bound = visit(((UnionClassType)t).getLub(), null);
                    return addTypeVar(bound, syms.botType, t.tsym);
                } else {
                    return super.visitClassType(t, null);
                }
            }

            CapturedType addTypeVar(Type upper, Type lower, Symbol owner) {
                CapturedType newTvar = new CapturedType(names.empty, owner, upper, lower, null);
                tvars.append(newTvar);
                return newTvar;
            }
        }

        Type res = new DenotableProjection(t).asDenotable();
        return res.isIntersection() || res.isUnion() ? asDenotable(res) : res;
    }
}

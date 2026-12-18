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
package hat.codebuilders;

import hat.dialect.HATOp;
import jdk.incubator.code.Op;
import optkl.codebuilders.BabylonOpDispatcher;
import optkl.codebuilders.ScopeAwareJavaOrC99StyleCodeBuilder;
import optkl.codebuilders.ScopedCodeBuilderContext;

import static hat.dialect.ArithMathOps.*;
import static hat.dialect.ArithMathOps.AddOp;
import static hat.dialect.ArithMathOps.ArithMathOp;
import static hat.dialect.ArithMathOps.CDivOp;
import static hat.dialect.ArithMathOps.ConstantOp;
import static hat.dialect.ArithMathOps.MMAOp;
import static hat.dialect.ArithMathOps.MinimumOp;
import static hat.dialect.ArithMathOps.PermuteOp;
import static hat.dialect.ArithMathOps.ReshapeOp;
import static hat.dialect.ArithMathOps.TransposeOp;
import static hat.dialect.HATPtrOp.HATPtrLengthOp;
import static hat.dialect.HATPtrOp.HATPtrLoadOp;
import static hat.dialect.HATPtrOp.HATPtrStoreOp;
import static hat.dialect.TileOps.*;
import static hat.dialect.TileOps.AsTypeOp;
import static hat.dialect.TileOps.TileAxesOp;
import static hat.dialect.TileOps.TileNumBlockOp;
import static hat.dialect.TileOps.GatherOp;
import static hat.dialect.TileOps.LoadOp;
import static hat.dialect.TileOps.OffsetOp;
import static hat.dialect.TileOps.ScatterOp;
import static hat.dialect.TileOps.StoreOp;
import static hat.dialect.TileOps.TOp;
import static hat.dialect.TileOps.TileArangeOp;
import static hat.dialect.TileOps.TileConvOp;
import static hat.dialect.TileOps.TileDimMapOp;
import static hat.dialect.TileOps.TileFullOp;
import static hat.dialect.TileOps.TileIndexOp;
import static hat.dialect.TileOps.TileIndicesOp;
import static hat.dialect.TileOps.TileIrangeOp;
import static hat.dialect.TileOps.TileNumOp;
import static hat.dialect.TileOps.TileOnesOp;
import static hat.dialect.TileOps.TilePidOp;
import static hat.dialect.TileOps.TileShapeOp;
import static hat.dialect.TileOps.TileSumOp;
import static hat.dialect.TileOps.TileZerosOp;

/* this should not be too C99 specific but can reference HAT ops.  */
public interface HATOpDispatcher<T extends ScopeAwareJavaOrC99StyleCodeBuilder<T>> extends BabylonOpDispatcher<T, ScopedCodeBuilderContext> {

    T hatPtrLoadOp(HATPtrLoadOp hatPtrLoadOp);

    T hatPtrStoreOp(HATPtrStoreOp hatPtrStoreOp);

    T hatPtrLengthOp(HATPtrLengthOp hatPtrLengthOp);

    T tileConstantOp(ConstantOp constantOp);

    T tileIdOp(TilePidOp tileIdOp);

    T tileLoadOp(LoadOp tileLoadOp);

    T tileAddOp(AddOp tileAddOp);

    T tileStoreOp(StoreOp tileStoreOp);

    T tileNumOp(TileNumOp tileNumOp);

    T tileFullOp(TileFullOp tileFullOp);

    T tileShapeOp(TileShapeOp tileShapeOp);

    T tileSumOp(TileSumOp tileSumOp);

    T tileIndexOp(TileIndexOp tileIndexOp);

    T tileTransposeOp(TransposeOp tileTransposeOp);

    T tileZerosOp(TileZerosOp tileZerosOp);

    T tileMMAOp(MMAOp tileMMAOp);

    T cDivOp(CDivOp cDivOp);

    T minOp(MinimumOp minOp);

    T tileIrangeOp(TileIrangeOp tileIrangeOp);

    T reshapeOp(ReshapeOp reshapeOp);

    T permuteOp(PermuteOp permuteOp);

    T tileDimOp(TileDimMapOp tileDimOp);

    T tileArangeOp(TileArangeOp tileArangeOp);

    T tileConvOp(TileConvOp tileConvOp);

    T tileOnesOp(TileOnesOp tileOnesOp);

    T tileGatherOp(GatherOp gatherOp);

    T tileScatterOp(ScatterOp scatterOp);

    T tileOffsetOp(OffsetOp offsetOp);

    T tileIndicesOp(TileIndicesOp indicesOp);

    T asTypeOp(AsTypeOp asTypeOp);

    T tileNumBlockOp(TileNumBlockOp tileNumBlockOp);

    T lessThanOp(LessThanOp lessThanOp);

    T greaterThanOp(GreaterThanOp greaterThanOp);

    T andOp(AndOp andOp);

    T orOp(OrOp orOp);

    T maxOp(MaxOp maxOp);

    T minOp(MinOp minOp);

    T maximumOp(MaximumOp maximumOp);

    T tileAxesOp(TileAxesOp tileAxesOp);

    T expOp(ExpOp expOp);

    T trueDivOp(TrueDivOp trueDivOp);

    T tileSubOp(SubOp subOp);

    T tileMulOp(MulOp mulOp);

    T exp2Op(Exp2Op exp2Op);

    T tileWhereOp(TileWhereOp whereOp);

    T sqrtOp(SqrtOp sqrtOp);

    T rsqrtOp(RsqrtOp rsqrtOp);

    T logOp(LogOp logOp);

    T log2Op(Log2Op log2Op);

    @Override
    default T recurse(Op op) {
        if (op instanceof HATOp hatOp) {
            switch (hatOp) {
                case HATPtrLoadOp hatPtrLoadOp -> hatPtrLoadOp(hatPtrLoadOp);
                case HATPtrStoreOp hatPtrStoreOp -> hatPtrStoreOp(hatPtrStoreOp);
                case HATPtrLengthOp hatPtrLengthOp -> hatPtrLengthOp(hatPtrLengthOp);
                default -> throw new IllegalStateException("handle nesting of hat op " + op);
            }
        } else if (op instanceof ArithMathOp arithMathOps) {
            switch (arithMathOps) {
                case ConstantOp constantOp -> tileConstantOp(constantOp);
                case AddOp addOp -> tileAddOp(addOp);
                case SubOp addOp -> tileSubOp(addOp);
                case MulOp mulOp -> tileMulOp(mulOp);
                case TransposeOp tileTransposeOp -> tileTransposeOp(tileTransposeOp);
                case MMAOp  tileMMAOp -> tileMMAOp(tileMMAOp);
                case CDivOp cDivOp -> cDivOp(cDivOp);
                case MinimumOp minOp -> minOp(minOp);
                case ReshapeOp reshapeOp -> reshapeOp(reshapeOp);
                case PermuteOp permuteOp -> permuteOp(permuteOp);
                case LessThanOp lessThanOp -> lessThanOp(lessThanOp);
                case GreaterThanOp greaterThanOp -> greaterThanOp(greaterThanOp);
                case AndOp andOp -> andOp(andOp);
                case OrOp orOp -> orOp(orOp);
                case MaxOp maxOp -> maxOp(maxOp);
                case MinOp minOp -> minOp(minOp);
                case MaximumOp maximumOp -> maximumOp(maximumOp);
                case ExpOp expOp -> expOp(expOp);
                case TrueDivOp trueDivOp -> trueDivOp(trueDivOp);
                case Exp2Op exp2Op -> exp2Op(exp2Op);
                case SqrtOp sqrtOp -> sqrtOp(sqrtOp);
                case RsqrtOp rsqrtOp -> rsqrtOp(rsqrtOp);
                case LogOp logOp -> logOp(logOp);
                case Log2Op log2Op -> log2Op(log2Op);
                default -> throw new IllegalStateException("handle nesting of Tile AritmeticMath op " + op);
            }
        } else if (op instanceof TOp tileOps) {
            switch (tileOps) {
                case TilePidOp idOp -> tileIdOp(idOp);
                case LoadOp loadOp -> tileLoadOp(loadOp);
                case StoreOp storeOp -> tileStoreOp(storeOp);
                case TileNumOp tileNumOp -> tileNumOp(tileNumOp);
                case TileFullOp tileFullOp -> tileFullOp(tileFullOp);
                case TileShapeOp tileShapeOp -> tileShapeOp(tileShapeOp);
                case TileSumOp tileSumOp -> tileSumOp(tileSumOp);
                case TileIndexOp tileIndexOp -> tileIndexOp(tileIndexOp);
                case TileZerosOp tileZerosOp -> tileZerosOp(tileZerosOp);
                case TileOnesOp tileOnesOp -> tileOnesOp(tileOnesOp);
                case TileIrangeOp tileIrangeOp -> tileIrangeOp(tileIrangeOp);
                case TileDimMapOp tileDimOp -> tileDimOp(tileDimOp);
                case TileArangeOp tileArangeOp -> tileArangeOp(tileArangeOp);
                case TileConvOp tileConvOp -> tileConvOp(tileConvOp);
                case GatherOp gatherOp -> tileGatherOp(gatherOp);
                case ScatterOp scatterOp -> tileScatterOp(scatterOp);
                case OffsetOp offsetOp -> tileOffsetOp(offsetOp);
                case TileIndicesOp indicesOp -> tileIndicesOp(indicesOp);
                case AsTypeOp asTypeOp -> asTypeOp(asTypeOp);
                case TileNumBlockOp tileNumBlockOp -> tileNumBlockOp(tileNumBlockOp);
                case TileAxesOp tileAxesOp -> tileAxesOp(tileAxesOp);
                case TileWhereOp whereOp -> tileWhereOp(whereOp);
                default -> throw new IllegalStateException("handle nesting of Tile TileOps.TOp " + op);
            }
        } else {
            BabylonOpDispatcher.super.recurse(op);
        }
        return (T) this;
    }
}

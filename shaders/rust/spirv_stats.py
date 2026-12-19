#!/usr/bin/env python3
"""Structural fingerprint for SPIR-V modules (Tier-1 CI telemetry).

Parses .spv binaries directly (stdlib only, no SPIRV-Tools needed) and reports
per-function structural counts that predict driver-compiler behavior, as
proposed for Rust-GPU/rust-gpu#315. The JSON output uses the field names and
semantics of rustgpu-bench/spirv-stats (rspirv-based) so both tools'
outputs are interchangeable:

  module:  path, bytes, functions, instructions, blocks, capabilities, entries
  entries: array in module function order (entry points and `fn%<id>` helpers
           interleaved as they appear):
           name, execution_model, instructions, blocks, phi_nodes,
           phi_per_block, branches, cond_branches, switches,
           selection_merges, loop_merges, access_chains, loads, stores,
           variables, fn_variables, function_calls, ext_insts, top_opcodes

`instructions` counts the instructions inside each function's blocks, keeping
OpLabel, OpFunction, OpFunctionParameter and OpFunctionEnd outside the block
instruction lists (matching rspirv's block instruction lists).

`top_opcodes` is an array of [opcode, count] pairs (top 25, count desc,
name asc). Opcode names omit the `Op` prefix to match rspirv's `Op` enum
(e.g. `FMul`, `CompositeExtract`); capability and execution-model names
keep their registry/rspirv spelling (e.g. `Shader`, `GLCompute`).

Usage:
  python3 spirv_stats.py [PATH ...] [-o stats.json] [--markdown]

PATH may be a .spv file or a directory (scanned recursively; `target` dirs are
skipped).
"""

import argparse
import json
import struct
import sys
from pathlib import Path

# SPIR-V opcodes used for the fingerprint
OP_EXT_INST = 12
OP_CAPABILITY = 17
OP_ENTRY_POINT = 15
OP_FUNCTION = 54
OP_FUNCTION_PARAMETER = 55
OP_FUNCTION_END = 56
OP_FUNCTION_CALL = 57
OP_VARIABLE = 59
OP_LOAD = 61
OP_STORE = 62
OP_ACCESS_CHAIN = 65
OP_IN_BOUNDS_ACCESS_CHAIN = 66
OP_PHI = 245
OP_LOOP_MERGE = 246
OP_SELECTION_MERGE = 247
OP_LABEL = 248
OP_BRANCH = 249
OP_BRANCH_CONDITIONAL = 250
OP_SWITCH = 251

STORAGE_CLASS_FUNCTION = 7

SPIRV_MAGIC_LE = 0x07230203
SPIRV_MAGIC_BE = 0x03022307

# Generated from the official SPIR-V registry (spirv.core.grammar.json)

OPCODE_NAMES = {
    0: "OpNop", 1: "OpUndef", 2: "OpSourceContinued", 3: "OpSource", 4: "OpSourceExtension", 5: "OpName",
    6: "OpMemberName", 7: "OpString", 8: "OpLine", 10: "OpExtension", 11: "OpExtInstImport",
    12: "OpExtInst", 14: "OpMemoryModel", 15: "OpEntryPoint", 16: "OpExecutionMode", 17: "OpCapability",
    19: "OpTypeVoid", 20: "OpTypeBool", 21: "OpTypeInt", 22: "OpTypeFloat", 23: "OpTypeVector",
    24: "OpTypeMatrix", 25: "OpTypeImage", 26: "OpTypeSampler", 27: "OpTypeSampledImage",
    28: "OpTypeArray", 29: "OpTypeRuntimeArray", 30: "OpTypeStruct", 31: "OpTypeOpaque",
    32: "OpTypePointer", 33: "OpTypeFunction", 34: "OpTypeEvent", 35: "OpTypeDeviceEvent",
    36: "OpTypeReserveId", 37: "OpTypeQueue", 38: "OpTypePipe", 39: "OpTypeForwardPointer",
    41: "OpConstantTrue", 42: "OpConstantFalse", 43: "OpConstant", 44: "OpConstantComposite",
    45: "OpConstantSampler", 46: "OpConstantNull", 48: "OpSpecConstantTrue", 49: "OpSpecConstantFalse",
    50: "OpSpecConstant", 51: "OpSpecConstantComposite", 52: "OpSpecConstantOp", 54: "OpFunction",
    55: "OpFunctionParameter", 56: "OpFunctionEnd", 57: "OpFunctionCall", 59: "OpVariable",
    60: "OpImageTexelPointer", 61: "OpLoad", 62: "OpStore", 63: "OpCopyMemory", 64: "OpCopyMemorySized",
    65: "OpAccessChain", 66: "OpInBoundsAccessChain", 67: "OpPtrAccessChain", 68: "OpArrayLength",
    69: "OpGenericPtrMemSemantics", 70: "OpInBoundsPtrAccessChain", 71: "OpDecorate",
    72: "OpMemberDecorate", 73: "OpDecorationGroup", 74: "OpGroupDecorate", 75: "OpGroupMemberDecorate",
    77: "OpVectorExtractDynamic", 78: "OpVectorInsertDynamic", 79: "OpVectorShuffle",
    80: "OpCompositeConstruct", 81: "OpCompositeExtract", 82: "OpCompositeInsert", 83: "OpCopyObject",
    84: "OpTranspose", 86: "OpSampledImage", 87: "OpImageSampleImplicitLod",
    88: "OpImageSampleExplicitLod", 89: "OpImageSampleDrefImplicitLod",
    90: "OpImageSampleDrefExplicitLod", 91: "OpImageSampleProjImplicitLod",
    92: "OpImageSampleProjExplicitLod", 93: "OpImageSampleProjDrefImplicitLod",
    94: "OpImageSampleProjDrefExplicitLod", 95: "OpImageFetch", 96: "OpImageGather",
    97: "OpImageDrefGather", 98: "OpImageRead", 99: "OpImageWrite", 100: "OpImage",
    101: "OpImageQueryFormat", 102: "OpImageQueryOrder", 103: "OpImageQuerySizeLod",
    104: "OpImageQuerySize", 105: "OpImageQueryLod", 106: "OpImageQueryLevels",
    107: "OpImageQuerySamples", 109: "OpConvertFToU", 110: "OpConvertFToS", 111: "OpConvertSToF",
    112: "OpConvertUToF", 113: "OpUConvert", 114: "OpSConvert", 115: "OpFConvert",
    116: "OpQuantizeToF16", 117: "OpConvertPtrToU", 118: "OpSatConvertSToU", 119: "OpSatConvertUToS",
    120: "OpConvertUToPtr", 121: "OpPtrCastToGeneric", 122: "OpGenericCastToPtr",
    123: "OpGenericCastToPtrExplicit", 124: "OpBitcast", 126: "OpSNegate", 127: "OpFNegate",
    128: "OpIAdd", 129: "OpFAdd", 130: "OpISub", 131: "OpFSub", 132: "OpIMul", 133: "OpFMul",
    134: "OpUDiv", 135: "OpSDiv", 136: "OpFDiv", 137: "OpUMod", 138: "OpSRem", 139: "OpSMod",
    140: "OpFRem", 141: "OpFMod", 142: "OpVectorTimesScalar", 143: "OpMatrixTimesScalar",
    144: "OpVectorTimesMatrix", 145: "OpMatrixTimesVector", 146: "OpMatrixTimesMatrix",
    147: "OpOuterProduct", 148: "OpDot", 149: "OpIAddCarry", 150: "OpISubBorrow", 151: "OpUMulExtended",
    152: "OpSMulExtended", 154: "OpAny", 155: "OpAll", 156: "OpIsNan", 157: "OpIsInf", 158: "OpIsFinite",
    159: "OpIsNormal", 160: "OpSignBitSet", 161: "OpLessOrGreater", 162: "OpOrdered", 163: "OpUnordered",
    164: "OpLogicalEqual", 165: "OpLogicalNotEqual", 166: "OpLogicalOr", 167: "OpLogicalAnd",
    168: "OpLogicalNot", 169: "OpSelect", 170: "OpIEqual", 171: "OpINotEqual", 172: "OpUGreaterThan",
    173: "OpSGreaterThan", 174: "OpUGreaterThanEqual", 175: "OpSGreaterThanEqual", 176: "OpULessThan",
    177: "OpSLessThan", 178: "OpULessThanEqual", 179: "OpSLessThanEqual", 180: "OpFOrdEqual",
    181: "OpFUnordEqual", 182: "OpFOrdNotEqual", 183: "OpFUnordNotEqual", 184: "OpFOrdLessThan",
    185: "OpFUnordLessThan", 186: "OpFOrdGreaterThan", 187: "OpFUnordGreaterThan",
    188: "OpFOrdLessThanEqual", 189: "OpFUnordLessThanEqual", 190: "OpFOrdGreaterThanEqual",
    191: "OpFUnordGreaterThanEqual", 194: "OpShiftRightLogical", 195: "OpShiftRightArithmetic",
    196: "OpShiftLeftLogical", 197: "OpBitwiseOr", 198: "OpBitwiseXor", 199: "OpBitwiseAnd",
    200: "OpNot", 201: "OpBitFieldInsert", 202: "OpBitFieldSExtract", 203: "OpBitFieldUExtract",
    204: "OpBitReverse", 205: "OpBitCount", 207: "OpDPdx", 208: "OpDPdy", 209: "OpFwidth",
    210: "OpDPdxFine", 211: "OpDPdyFine", 212: "OpFwidthFine", 213: "OpDPdxCoarse", 214: "OpDPdyCoarse",
    215: "OpFwidthCoarse", 218: "OpEmitVertex", 219: "OpEndPrimitive", 220: "OpEmitStreamVertex",
    221: "OpEndStreamPrimitive", 224: "OpControlBarrier", 225: "OpMemoryBarrier", 227: "OpAtomicLoad",
    228: "OpAtomicStore", 229: "OpAtomicExchange", 230: "OpAtomicCompareExchange",
    231: "OpAtomicCompareExchangeWeak", 232: "OpAtomicIIncrement", 233: "OpAtomicIDecrement",
    234: "OpAtomicIAdd", 235: "OpAtomicISub", 236: "OpAtomicSMin", 237: "OpAtomicUMin",
    238: "OpAtomicSMax", 239: "OpAtomicUMax", 240: "OpAtomicAnd", 241: "OpAtomicOr", 242: "OpAtomicXor",
    245: "OpPhi", 246: "OpLoopMerge", 247: "OpSelectionMerge", 248: "OpLabel", 249: "OpBranch",
    250: "OpBranchConditional", 251: "OpSwitch", 252: "OpKill", 253: "OpReturn", 254: "OpReturnValue",
    255: "OpUnreachable", 256: "OpLifetimeStart", 257: "OpLifetimeStop", 259: "OpGroupAsyncCopy",
    260: "OpGroupWaitEvents", 261: "OpGroupAll", 262: "OpGroupAny", 263: "OpGroupBroadcast",
    264: "OpGroupIAdd", 265: "OpGroupFAdd", 266: "OpGroupFMin", 267: "OpGroupUMin", 268: "OpGroupSMin",
    269: "OpGroupFMax", 270: "OpGroupUMax", 271: "OpGroupSMax", 274: "OpReadPipe", 275: "OpWritePipe",
    276: "OpReservedReadPipe", 277: "OpReservedWritePipe", 278: "OpReserveReadPipePackets",
    279: "OpReserveWritePipePackets", 280: "OpCommitReadPipe", 281: "OpCommitWritePipe",
    282: "OpIsValidReserveId", 283: "OpGetNumPipePackets", 284: "OpGetMaxPipePackets",
    285: "OpGroupReserveReadPipePackets", 286: "OpGroupReserveWritePipePackets",
    287: "OpGroupCommitReadPipe", 288: "OpGroupCommitWritePipe", 291: "OpEnqueueMarker",
    292: "OpEnqueueKernel", 293: "OpGetKernelNDrangeSubGroupCount",
    294: "OpGetKernelNDrangeMaxSubGroupSize", 295: "OpGetKernelWorkGroupSize",
    296: "OpGetKernelPreferredWorkGroupSizeMultiple", 297: "OpRetainEvent", 298: "OpReleaseEvent",
    299: "OpCreateUserEvent", 300: "OpIsValidEvent", 301: "OpSetUserEventStatus",
    302: "OpCaptureEventProfilingInfo", 303: "OpGetDefaultQueue", 304: "OpBuildNDRange",
    305: "OpImageSparseSampleImplicitLod", 306: "OpImageSparseSampleExplicitLod",
    307: "OpImageSparseSampleDrefImplicitLod", 308: "OpImageSparseSampleDrefExplicitLod",
    309: "OpImageSparseSampleProjImplicitLod", 310: "OpImageSparseSampleProjExplicitLod",
    311: "OpImageSparseSampleProjDrefImplicitLod", 312: "OpImageSparseSampleProjDrefExplicitLod",
    313: "OpImageSparseFetch", 314: "OpImageSparseGather", 315: "OpImageSparseDrefGather",
    316: "OpImageSparseTexelsResident", 317: "OpNoLine", 318: "OpAtomicFlagTestAndSet",
    319: "OpAtomicFlagClear", 320: "OpImageSparseRead", 321: "OpSizeOf", 322: "OpTypePipeStorage",
    323: "OpConstantPipeStorage", 324: "OpCreatePipeFromPipeStorage",
    325: "OpGetKernelLocalSizeForSubgroupCount", 326: "OpGetKernelMaxNumSubgroups",
    327: "OpTypeNamedBarrier", 328: "OpNamedBarrierInitialize", 329: "OpMemoryNamedBarrier",
    330: "OpModuleProcessed", 331: "OpExecutionModeId", 332: "OpDecorateId",
    333: "OpGroupNonUniformElect", 334: "OpGroupNonUniformAll", 335: "OpGroupNonUniformAny",
    336: "OpGroupNonUniformAllEqual", 337: "OpGroupNonUniformBroadcast",
    338: "OpGroupNonUniformBroadcastFirst", 339: "OpGroupNonUniformBallot",
    340: "OpGroupNonUniformInverseBallot", 341: "OpGroupNonUniformBallotBitExtract",
    342: "OpGroupNonUniformBallotBitCount", 343: "OpGroupNonUniformBallotFindLSB",
    344: "OpGroupNonUniformBallotFindMSB", 345: "OpGroupNonUniformShuffle",
    346: "OpGroupNonUniformShuffleXor", 347: "OpGroupNonUniformShuffleUp",
    348: "OpGroupNonUniformShuffleDown", 349: "OpGroupNonUniformIAdd", 350: "OpGroupNonUniformFAdd",
    351: "OpGroupNonUniformIMul", 352: "OpGroupNonUniformFMul", 353: "OpGroupNonUniformSMin",
    354: "OpGroupNonUniformUMin", 355: "OpGroupNonUniformFMin", 356: "OpGroupNonUniformSMax",
    357: "OpGroupNonUniformUMax", 358: "OpGroupNonUniformFMax", 359: "OpGroupNonUniformBitwiseAnd",
    360: "OpGroupNonUniformBitwiseOr", 361: "OpGroupNonUniformBitwiseXor",
    362: "OpGroupNonUniformLogicalAnd", 363: "OpGroupNonUniformLogicalOr",
    364: "OpGroupNonUniformLogicalXor", 365: "OpGroupNonUniformQuadBroadcast",
    366: "OpGroupNonUniformQuadSwap", 400: "OpCopyLogical", 401: "OpPtrEqual", 402: "OpPtrNotEqual",
    403: "OpPtrDiff", 4160: "OpColorAttachmentReadEXT", 4161: "OpDepthAttachmentReadEXT",
    4162: "OpStencilAttachmentReadEXT", 4163: "OpTypeTensorARM", 4164: "OpTensorReadARM",
    4165: "OpTensorWriteARM", 4166: "OpTensorQuerySizeARM", 4181: "OpGraphConstantARM",
    4182: "OpGraphEntryPointARM", 4183: "OpGraphARM", 4184: "OpGraphInputARM",
    4185: "OpGraphSetOutputARM", 4186: "OpGraphEndARM", 4190: "OpTypeGraphARM",
    4195: "OpBitcastExtractEXT", 4416: "OpTerminateInvocation", 4417: "OpTypeUntypedPointerKHR",
    4418: "OpUntypedVariableKHR", 4419: "OpUntypedAccessChainKHR",
    4420: "OpUntypedInBoundsAccessChainKHR", 4421: "OpSubgroupBallotKHR",
    4422: "OpSubgroupFirstInvocationKHR", 4423: "OpUntypedPtrAccessChainKHR",
    4424: "OpUntypedInBoundsPtrAccessChainKHR", 4425: "OpUntypedArrayLengthKHR",
    4426: "OpUntypedPrefetchKHR", 4427: "OpFmaKHR", 4428: "OpSubgroupAllKHR", 4429: "OpSubgroupAnyKHR",
    4430: "OpSubgroupAllEqualKHR", 4431: "OpGroupNonUniformRotateKHR",
    4432: "OpSubgroupReadInvocationKHR", 4433: "OpExtInstWithForwardRefsKHR",
    4434: "OpUntypedGroupAsyncCopyKHR", 4445: "OpTraceRayKHR", 4446: "OpExecuteCallableKHR",
    4447: "OpConvertUToAccelerationStructureKHR", 4448: "OpIgnoreIntersectionKHR",
    4449: "OpTerminateRayKHR", 4450: "OpSDot", 4451: "OpUDot", 4452: "OpSUDot", 4453: "OpSDotAccSat",
    4454: "OpUDotAccSat", 4455: "OpSUDotAccSat", 4456: "OpTypeCooperativeMatrixKHR",
    4457: "OpCooperativeMatrixLoadKHR", 4458: "OpCooperativeMatrixStoreKHR",
    4459: "OpCooperativeMatrixMulAddKHR", 4460: "OpCooperativeMatrixLengthKHR",
    4461: "OpConstantCompositeReplicateEXT", 4462: "OpSpecConstantCompositeReplicateEXT",
    4463: "OpCompositeConstructReplicateEXT", 4472: "OpTypeRayQueryKHR", 4473: "OpRayQueryInitializeKHR",
    4474: "OpRayQueryTerminateKHR", 4475: "OpRayQueryGenerateIntersectionKHR",
    4476: "OpRayQueryConfirmIntersectionKHR", 4477: "OpRayQueryProceedKHR",
    4479: "OpRayQueryGetIntersectionTypeKHR", 4480: "OpImageSampleWeightedQCOM",
    4481: "OpImageBoxFilterQCOM", 4482: "OpImageBlockMatchSSDQCOM", 4483: "OpImageBlockMatchSADQCOM",
    4497: "OpBitCastArrayQCOM", 4500: "OpImageBlockMatchWindowSSDQCOM",
    4501: "OpImageBlockMatchWindowSADQCOM", 4502: "OpImageBlockMatchGatherSSDQCOM",
    4503: "OpImageBlockMatchGatherSADQCOM", 4505: "OpBFloat16MulAddQCOM", 4537: "OpImageVectorReadQCOM",
    4538: "OpImageVectorWriteQCOM", 4540: "OpCompositeConstructCoopMatQCOM",
    4541: "OpCompositeExtractCoopMatQCOM", 4542: "OpExtractSubArrayQCOM", 4545: "OpImageGatherQCOM",
    5000: "OpGroupIAddNonUniformAMD", 5001: "OpGroupFAddNonUniformAMD", 5002: "OpGroupFMinNonUniformAMD",
    5003: "OpGroupUMinNonUniformAMD", 5004: "OpGroupSMinNonUniformAMD", 5005: "OpGroupFMaxNonUniformAMD",
    5006: "OpGroupUMaxNonUniformAMD", 5007: "OpGroupSMaxNonUniformAMD", 5011: "OpFragmentMaskFetchAMD",
    5012: "OpFragmentFetchAMD", 5056: "OpReadClockKHR", 5074: "OpAllocateNodePayloadsAMDX",
    5075: "OpEnqueueNodePayloadsAMDX", 5076: "OpTypeNodePayloadArrayAMDX",
    5078: "OpFinishWritingNodePayloadAMDX", 5090: "OpNodePayloadArrayLengthAMDX",
    5101: "OpIsNodePayloadValidAMDX", 5103: "OpConstantStringAMDX", 5104: "OpSpecConstantStringAMDX",
    5110: "OpGroupNonUniformQuadAllKHR", 5111: "OpGroupNonUniformQuadAnyKHR", 5115: "OpTypeBufferEXT",
    5119: "OpBufferPointerEXT", 5121: "OpAbortKHR", 5126: "OpUntypedImageTexelPointerEXT",
    5127: "OpMemberDecorateIdEXT", 5129: "OpConstantSizeOfEXT", 5147: "OpConstantDataKHR",
    5148: "OpSpecConstantDataKHR", 5158: "OpPoisonKHR", 5159: "OpFreezeKHR",
    5193: "OpGetInstanceCustomIndexAtLevelAMDX", 5194: "OpGetInstanceIdAtLevelAMDX",
    5195: "OpGetObjectToWorldAtLevelAMDX", 5196: "OpGetWorldToObjectAtLevelAMDX",
    5197: "OpRayQueryGetIntersectionInstanceLevelAMDX",
    5198: "OpRayQueryGetIntersectionInstanceCustomIndexAtLevelAMDX",
    5199: "OpRayQueryGetIntersectionInstanceIdAtLevelAMDX",
    5200: "OpRayQueryGetIntersectionObjectToWorldAtLevelAMDX",
    5201: "OpRayQueryGetIntersectionWorldToObjectAtLevelAMDX", 5249: "OpHitObjectRecordHitMotionNV",
    5250: "OpHitObjectRecordHitWithIndexMotionNV", 5251: "OpHitObjectRecordMissMotionNV",
    5252: "OpHitObjectGetWorldToObjectNV", 5253: "OpHitObjectGetObjectToWorldNV",
    5254: "OpHitObjectGetObjectRayDirectionNV", 5255: "OpHitObjectGetObjectRayOriginNV",
    5256: "OpHitObjectTraceRayMotionNV", 5257: "OpHitObjectGetShaderRecordBufferHandleNV",
    5258: "OpHitObjectGetShaderBindingTableRecordIndexNV", 5259: "OpHitObjectRecordEmptyNV",
    5260: "OpHitObjectTraceRayNV", 5261: "OpHitObjectRecordHitNV",
    5262: "OpHitObjectRecordHitWithIndexNV", 5263: "OpHitObjectRecordMissNV",
    5264: "OpHitObjectExecuteShaderNV", 5265: "OpHitObjectGetCurrentTimeNV",
    5266: "OpHitObjectGetAttributesNV", 5267: "OpHitObjectGetHitKindNV",
    5268: "OpHitObjectGetPrimitiveIndexNV", 5269: "OpHitObjectGetGeometryIndexNV",
    5270: "OpHitObjectGetInstanceIdNV", 5271: "OpHitObjectGetInstanceCustomIndexNV",
    5272: "OpHitObjectGetWorldRayDirectionNV", 5273: "OpHitObjectGetWorldRayOriginNV",
    5274: "OpHitObjectGetRayTMaxNV", 5275: "OpHitObjectGetRayTMinNV", 5276: "OpHitObjectIsEmptyNV",
    5277: "OpHitObjectIsHitNV", 5278: "OpHitObjectIsMissNV", 5279: "OpReorderThreadWithHitObjectNV",
    5280: "OpReorderThreadWithHintNV", 5281: "OpTypeHitObjectNV", 5283: "OpImageSampleFootprintNV",
    5288: "OpTypeVectorIdEXT", 5289: "OpCooperativeVectorMatrixMulNV",
    5290: "OpCooperativeVectorOuterProductAccumulateNV",
    5291: "OpCooperativeVectorReduceSumAccumulateNV", 5292: "OpCooperativeVectorMatrixMulAddNV",
    5293: "OpCooperativeMatrixConvertUseEXT", 5294: "OpEmitMeshTasksEXT", 5295: "OpSetMeshOutputsEXT",
    5296: "OpGroupNonUniformPartitionEXT", 5299: "OpWritePackedPrimitiveIndices4x8NV",
    5300: "OpFetchMicroTriangleVertexPositionNV", 5301: "OpFetchMicroTriangleVertexBarycentricNV",
    5302: "OpCooperativeVectorLoadNV", 5303: "OpCooperativeVectorStoreNV",
    5304: "OpHitObjectRecordFromQueryEXT", 5305: "OpHitObjectRecordMissEXT",
    5306: "OpHitObjectRecordMissMotionEXT", 5307: "OpHitObjectGetIntersectionTriangleVertexPositionsEXT",
    5308: "OpHitObjectGetRayFlagsEXT", 5309: "OpHitObjectSetShaderBindingTableRecordIndexEXT",
    5310: "OpHitObjectReorderExecuteShaderEXT", 5311: "OpHitObjectTraceReorderExecuteEXT",
    5312: "OpHitObjectTraceMotionReorderExecuteEXT", 5313: "OpTypeHitObjectEXT",
    5314: "OpReorderThreadWithHintEXT", 5315: "OpReorderThreadWithHitObjectEXT",
    5316: "OpHitObjectTraceRayEXT", 5317: "OpHitObjectTraceRayMotionEXT",
    5318: "OpHitObjectRecordEmptyEXT", 5319: "OpHitObjectExecuteShaderEXT",
    5320: "OpHitObjectGetCurrentTimeEXT", 5321: "OpHitObjectGetAttributesEXT",
    5322: "OpHitObjectGetHitKindEXT", 5323: "OpHitObjectGetPrimitiveIndexEXT",
    5324: "OpHitObjectGetGeometryIndexEXT", 5325: "OpHitObjectGetInstanceIdEXT",
    5326: "OpHitObjectGetInstanceCustomIndexEXT", 5327: "OpHitObjectGetObjectRayOriginEXT",
    5328: "OpHitObjectGetObjectRayDirectionEXT", 5329: "OpHitObjectGetWorldRayDirectionEXT",
    5330: "OpHitObjectGetWorldRayOriginEXT", 5331: "OpHitObjectGetObjectToWorldEXT",
    5332: "OpHitObjectGetWorldToObjectEXT", 5333: "OpHitObjectGetRayTMaxEXT",
    5334: "OpReportIntersectionKHR", 5335: "OpIgnoreIntersectionNV", 5336: "OpTerminateRayNV",
    5337: "OpTraceNV", 5338: "OpTraceMotionNV", 5339: "OpTraceRayMotionNV",
    5340: "OpRayQueryGetIntersectionTriangleVertexPositionsKHR", 5341: "OpTypeAccelerationStructureKHR",
    5344: "OpExecuteCallableNV", 5345: "OpRayQueryGetIntersectionClusterIdNV",
    5346: "OpHitObjectGetClusterIdNV", 5347: "OpHitObjectGetRayTMinEXT",
    5348: "OpHitObjectGetShaderBindingTableRecordIndexEXT",
    5349: "OpHitObjectGetShaderRecordBufferHandleEXT", 5350: "OpHitObjectIsEmptyEXT",
    5351: "OpHitObjectIsHitEXT", 5352: "OpHitObjectIsMissEXT", 5358: "OpTypeCooperativeMatrixNV",
    5359: "OpCooperativeMatrixLoadNV", 5360: "OpCooperativeMatrixStoreNV",
    5361: "OpCooperativeMatrixMulAddNV", 5362: "OpCooperativeMatrixLengthNV",
    5363: "OpCooperativeMatrixGetCoordinateEXT", 5364: "OpBeginInvocationInterlockEXT",
    5365: "OpEndInvocationInterlockEXT", 5366: "OpCooperativeMatrixReduceEXT",
    5367: "OpCooperativeMatrixLoadTensorNV", 5368: "OpCooperativeMatrixStoreTensorNV",
    5369: "OpCooperativeMatrixPerElementOpEXT", 5370: "OpTypeTensorLayoutNV", 5371: "OpTypeTensorViewNV",
    5372: "OpCreateTensorLayoutNV", 5373: "OpTensorLayoutSetDimensionNV",
    5374: "OpTensorLayoutSetStrideNV", 5375: "OpTensorLayoutSliceNV",
    5376: "OpTensorLayoutSetClampValueNV", 5377: "OpCreateTensorViewNV",
    5378: "OpTensorViewSetDimensionNV", 5379: "OpTensorViewSetStrideNV",
    5380: "OpDemoteToHelperInvocation", 5381: "OpIsHelperInvocationEXT", 5382: "OpTensorViewSetClipNV",
    5384: "OpTensorLayoutSetBlockSizeNV", 5387: "OpTypeCooperativeVectorMatrixEXT",
    5390: "OpCooperativeMatrixTransposeNV", 5391: "OpConvertUToImageNV", 5392: "OpConvertUToSamplerNV",
    5393: "OpConvertImageToUNV", 5394: "OpConvertSamplerToUNV", 5395: "OpConvertUToSampledImageNV",
    5396: "OpConvertSampledImageToUNV", 5397: "OpSamplerImageAddressingModeNV",
    5398: "OpRawAccessChainNV", 5427: "OpRayQueryGetIntersectionSpherePositionNV",
    5428: "OpRayQueryGetIntersectionSphereRadiusNV", 5429: "OpRayQueryGetIntersectionLSSPositionsNV",
    5430: "OpRayQueryGetIntersectionLSSRadiiNV", 5431: "OpRayQueryGetIntersectionLSSHitValueNV",
    5432: "OpHitObjectGetSpherePositionNV", 5433: "OpHitObjectGetSphereRadiusNV",
    5434: "OpHitObjectGetLSSPositionsNV", 5435: "OpHitObjectGetLSSRadiiNV",
    5436: "OpHitObjectIsSphereHitNV", 5437: "OpHitObjectIsLSSHitNV", 5438: "OpRayQueryIsSphereHitNV",
    5439: "OpRayQueryIsLSSHitNV", 5450: "OpCooperativeVectorMatrixLoadEXT",
    5451: "OpCooperativeVectorMatrixMulEXT", 5452: "OpCooperativeVectorMatrixMulAddEXT",
    5453: "OpCooperativeVectorOuterProductEXT", 5454: "OpCooperativeVectorMatrixAccumulateEXT",
    5571: "OpSubgroupShuffleINTEL", 5572: "OpSubgroupShuffleDownINTEL", 5573: "OpSubgroupShuffleUpINTEL",
    5574: "OpSubgroupShuffleXorINTEL", 5575: "OpSubgroupBlockReadINTEL",
    5576: "OpSubgroupBlockWriteINTEL", 5577: "OpSubgroupImageBlockReadINTEL",
    5578: "OpSubgroupImageBlockWriteINTEL", 5580: "OpSubgroupImageMediaBlockReadINTEL",
    5581: "OpSubgroupImageMediaBlockWriteINTEL", 5585: "OpUCountLeadingZerosINTEL",
    5586: "OpUCountTrailingZerosINTEL", 5587: "OpAbsISubINTEL", 5588: "OpAbsUSubINTEL",
    5589: "OpIAddSatINTEL", 5590: "OpUAddSatINTEL", 5591: "OpIAverageINTEL", 5592: "OpUAverageINTEL",
    5593: "OpIAverageRoundedINTEL", 5594: "OpUAverageRoundedINTEL", 5595: "OpISubSatINTEL",
    5596: "OpUSubSatINTEL", 5597: "OpIMul32x16INTEL", 5598: "OpUMul32x16INTEL",
    5600: "OpConstantFunctionPointerINTEL", 5601: "OpFunctionPointerCallINTEL", 5609: "OpAsmTargetINTEL",
    5610: "OpAsmINTEL", 5611: "OpAsmCallINTEL", 5614: "OpAtomicFMinEXT", 5615: "OpAtomicFMaxEXT",
    5630: "OpAssumeTrueKHR", 5631: "OpExpectKHR", 5632: "OpDecorateString",
    5633: "OpMemberDecorateString", 5699: "OpVmeImageINTEL", 5700: "OpTypeVmeImageINTEL",
    5701: "OpTypeAvcImePayloadINTEL", 5702: "OpTypeAvcRefPayloadINTEL", 5703: "OpTypeAvcSicPayloadINTEL",
    5704: "OpTypeAvcMcePayloadINTEL", 5705: "OpTypeAvcMceResultINTEL", 5706: "OpTypeAvcImeResultINTEL",
    5707: "OpTypeAvcImeResultSingleReferenceStreamoutINTEL",
    5708: "OpTypeAvcImeResultDualReferenceStreamoutINTEL",
    5709: "OpTypeAvcImeSingleReferenceStreaminINTEL", 5710: "OpTypeAvcImeDualReferenceStreaminINTEL",
    5711: "OpTypeAvcRefResultINTEL", 5712: "OpTypeAvcSicResultINTEL",
    5713: "OpSubgroupAvcMceGetDefaultInterBaseMultiReferencePenaltyINTEL",
    5714: "OpSubgroupAvcMceSetInterBaseMultiReferencePenaltyINTEL",
    5715: "OpSubgroupAvcMceGetDefaultInterShapePenaltyINTEL",
    5716: "OpSubgroupAvcMceSetInterShapePenaltyINTEL",
    5717: "OpSubgroupAvcMceGetDefaultInterDirectionPenaltyINTEL",
    5718: "OpSubgroupAvcMceSetInterDirectionPenaltyINTEL",
    5719: "OpSubgroupAvcMceGetDefaultIntraLumaShapePenaltyINTEL",
    5720: "OpSubgroupAvcMceGetDefaultInterMotionVectorCostTableINTEL",
    5721: "OpSubgroupAvcMceGetDefaultHighPenaltyCostTableINTEL",
    5722: "OpSubgroupAvcMceGetDefaultMediumPenaltyCostTableINTEL",
    5723: "OpSubgroupAvcMceGetDefaultLowPenaltyCostTableINTEL",
    5724: "OpSubgroupAvcMceSetMotionVectorCostFunctionINTEL",
    5725: "OpSubgroupAvcMceGetDefaultIntraLumaModePenaltyINTEL",
    5726: "OpSubgroupAvcMceGetDefaultNonDcLumaIntraPenaltyINTEL",
    5727: "OpSubgroupAvcMceGetDefaultIntraChromaModeBasePenaltyINTEL",
    5728: "OpSubgroupAvcMceSetAcOnlyHaarINTEL",
    5729: "OpSubgroupAvcMceSetSourceInterlacedFieldPolarityINTEL",
    5730: "OpSubgroupAvcMceSetSingleReferenceInterlacedFieldPolarityINTEL",
    5731: "OpSubgroupAvcMceSetDualReferenceInterlacedFieldPolaritiesINTEL",
    5732: "OpSubgroupAvcMceConvertToImePayloadINTEL", 5733: "OpSubgroupAvcMceConvertToImeResultINTEL",
    5734: "OpSubgroupAvcMceConvertToRefPayloadINTEL", 5735: "OpSubgroupAvcMceConvertToRefResultINTEL",
    5736: "OpSubgroupAvcMceConvertToSicPayloadINTEL", 5737: "OpSubgroupAvcMceConvertToSicResultINTEL",
    5738: "OpSubgroupAvcMceGetMotionVectorsINTEL", 5739: "OpSubgroupAvcMceGetInterDistortionsINTEL",
    5740: "OpSubgroupAvcMceGetBestInterDistortionsINTEL",
    5741: "OpSubgroupAvcMceGetInterMajorShapeINTEL", 5742: "OpSubgroupAvcMceGetInterMinorShapeINTEL",
    5743: "OpSubgroupAvcMceGetInterDirectionsINTEL",
    5744: "OpSubgroupAvcMceGetInterMotionVectorCountINTEL",
    5745: "OpSubgroupAvcMceGetInterReferenceIdsINTEL",
    5746: "OpSubgroupAvcMceGetInterReferenceInterlacedFieldPolaritiesINTEL",
    5747: "OpSubgroupAvcImeInitializeINTEL", 5748: "OpSubgroupAvcImeSetSingleReferenceINTEL",
    5749: "OpSubgroupAvcImeSetDualReferenceINTEL", 5750: "OpSubgroupAvcImeRefWindowSizeINTEL",
    5751: "OpSubgroupAvcImeAdjustRefOffsetINTEL", 5752: "OpSubgroupAvcImeConvertToMcePayloadINTEL",
    5753: "OpSubgroupAvcImeSetMaxMotionVectorCountINTEL",
    5754: "OpSubgroupAvcImeSetUnidirectionalMixDisableINTEL",
    5755: "OpSubgroupAvcImeSetEarlySearchTerminationThresholdINTEL",
    5756: "OpSubgroupAvcImeSetWeightedSadINTEL",
    5757: "OpSubgroupAvcImeEvaluateWithSingleReferenceINTEL",
    5758: "OpSubgroupAvcImeEvaluateWithDualReferenceINTEL",
    5759: "OpSubgroupAvcImeEvaluateWithSingleReferenceStreaminINTEL",
    5760: "OpSubgroupAvcImeEvaluateWithDualReferenceStreaminINTEL",
    5761: "OpSubgroupAvcImeEvaluateWithSingleReferenceStreamoutINTEL",
    5762: "OpSubgroupAvcImeEvaluateWithDualReferenceStreamoutINTEL",
    5763: "OpSubgroupAvcImeEvaluateWithSingleReferenceStreaminoutINTEL",
    5764: "OpSubgroupAvcImeEvaluateWithDualReferenceStreaminoutINTEL",
    5765: "OpSubgroupAvcImeConvertToMceResultINTEL",
    5766: "OpSubgroupAvcImeGetSingleReferenceStreaminINTEL",
    5767: "OpSubgroupAvcImeGetDualReferenceStreaminINTEL",
    5768: "OpSubgroupAvcImeStripSingleReferenceStreamoutINTEL",
    5769: "OpSubgroupAvcImeStripDualReferenceStreamoutINTEL",
    5770: "OpSubgroupAvcImeGetStreamoutSingleReferenceMajorShapeMotionVectorsINTEL",
    5771: "OpSubgroupAvcImeGetStreamoutSingleReferenceMajorShapeDistortionsINTEL",
    5772: "OpSubgroupAvcImeGetStreamoutSingleReferenceMajorShapeReferenceIdsINTEL",
    5773: "OpSubgroupAvcImeGetStreamoutDualReferenceMajorShapeMotionVectorsINTEL",
    5774: "OpSubgroupAvcImeGetStreamoutDualReferenceMajorShapeDistortionsINTEL",
    5775: "OpSubgroupAvcImeGetStreamoutDualReferenceMajorShapeReferenceIdsINTEL",
    5776: "OpSubgroupAvcImeGetBorderReachedINTEL",
    5777: "OpSubgroupAvcImeGetTruncatedSearchIndicationINTEL",
    5778: "OpSubgroupAvcImeGetUnidirectionalEarlySearchTerminationINTEL",
    5779: "OpSubgroupAvcImeGetWeightingPatternMinimumMotionVectorINTEL",
    5780: "OpSubgroupAvcImeGetWeightingPatternMinimumDistortionINTEL",
    5781: "OpSubgroupAvcFmeInitializeINTEL", 5782: "OpSubgroupAvcBmeInitializeINTEL",
    5783: "OpSubgroupAvcRefConvertToMcePayloadINTEL",
    5784: "OpSubgroupAvcRefSetBidirectionalMixDisableINTEL",
    5785: "OpSubgroupAvcRefSetBilinearFilterEnableINTEL",
    5786: "OpSubgroupAvcRefEvaluateWithSingleReferenceINTEL",
    5787: "OpSubgroupAvcRefEvaluateWithDualReferenceINTEL",
    5788: "OpSubgroupAvcRefEvaluateWithMultiReferenceINTEL",
    5789: "OpSubgroupAvcRefEvaluateWithMultiReferenceInterlacedINTEL",
    5790: "OpSubgroupAvcRefConvertToMceResultINTEL", 5791: "OpSubgroupAvcSicInitializeINTEL",
    5792: "OpSubgroupAvcSicConfigureSkcINTEL", 5793: "OpSubgroupAvcSicConfigureIpeLumaINTEL",
    5794: "OpSubgroupAvcSicConfigureIpeLumaChromaINTEL",
    5795: "OpSubgroupAvcSicGetMotionVectorMaskINTEL", 5796: "OpSubgroupAvcSicConvertToMcePayloadINTEL",
    5797: "OpSubgroupAvcSicSetIntraLumaShapePenaltyINTEL",
    5798: "OpSubgroupAvcSicSetIntraLumaModeCostFunctionINTEL",
    5799: "OpSubgroupAvcSicSetIntraChromaModeCostFunctionINTEL",
    5800: "OpSubgroupAvcSicSetBilinearFilterEnableINTEL",
    5801: "OpSubgroupAvcSicSetSkcForwardTransformEnableINTEL",
    5802: "OpSubgroupAvcSicSetBlockBasedRawSkipSadINTEL", 5803: "OpSubgroupAvcSicEvaluateIpeINTEL",
    5804: "OpSubgroupAvcSicEvaluateWithSingleReferenceINTEL",
    5805: "OpSubgroupAvcSicEvaluateWithDualReferenceINTEL",
    5806: "OpSubgroupAvcSicEvaluateWithMultiReferenceINTEL",
    5807: "OpSubgroupAvcSicEvaluateWithMultiReferenceInterlacedINTEL",
    5808: "OpSubgroupAvcSicConvertToMceResultINTEL", 5809: "OpSubgroupAvcSicGetIpeLumaShapeINTEL",
    5810: "OpSubgroupAvcSicGetBestIpeLumaDistortionINTEL",
    5811: "OpSubgroupAvcSicGetBestIpeChromaDistortionINTEL",
    5812: "OpSubgroupAvcSicGetPackedIpeLumaModesINTEL", 5813: "OpSubgroupAvcSicGetIpeChromaModeINTEL",
    5814: "OpSubgroupAvcSicGetPackedSkcLumaCountThresholdINTEL",
    5815: "OpSubgroupAvcSicGetPackedSkcLumaSumThresholdINTEL",
    5816: "OpSubgroupAvcSicGetInterRawSadsINTEL", 5818: "OpVariableLengthArrayINTEL",
    5819: "OpSaveMemoryINTEL", 5820: "OpRestoreMemoryINTEL", 5840: "OpArbitraryFloatSinCosPiALTERA",
    5841: "OpArbitraryFloatCastALTERA", 5842: "OpArbitraryFloatCastFromIntALTERA",
    5843: "OpArbitraryFloatCastToIntALTERA", 5846: "OpArbitraryFloatAddALTERA",
    5847: "OpArbitraryFloatSubALTERA", 5848: "OpArbitraryFloatMulALTERA",
    5849: "OpArbitraryFloatDivALTERA", 5850: "OpArbitraryFloatGTALTERA",
    5851: "OpArbitraryFloatGEALTERA", 5852: "OpArbitraryFloatLTALTERA", 5853: "OpArbitraryFloatLEALTERA",
    5854: "OpArbitraryFloatEQALTERA", 5855: "OpArbitraryFloatRecipALTERA",
    5856: "OpArbitraryFloatRSqrtALTERA", 5857: "OpArbitraryFloatCbrtALTERA",
    5858: "OpArbitraryFloatHypotALTERA", 5859: "OpArbitraryFloatSqrtALTERA",
    5860: "OpArbitraryFloatLogINTEL", 5861: "OpArbitraryFloatLog2INTEL",
    5862: "OpArbitraryFloatLog10INTEL", 5863: "OpArbitraryFloatLog1pINTEL",
    5864: "OpArbitraryFloatExpINTEL", 5865: "OpArbitraryFloatExp2INTEL",
    5866: "OpArbitraryFloatExp10INTEL", 5867: "OpArbitraryFloatExpm1INTEL",
    5868: "OpArbitraryFloatSinINTEL", 5869: "OpArbitraryFloatCosINTEL",
    5870: "OpArbitraryFloatSinCosINTEL", 5871: "OpArbitraryFloatSinPiINTEL",
    5872: "OpArbitraryFloatCosPiINTEL", 5873: "OpArbitraryFloatASinINTEL",
    5874: "OpArbitraryFloatASinPiINTEL", 5875: "OpArbitraryFloatACosINTEL",
    5876: "OpArbitraryFloatACosPiINTEL", 5877: "OpArbitraryFloatATanINTEL",
    5878: "OpArbitraryFloatATanPiINTEL", 5879: "OpArbitraryFloatATan2INTEL",
    5880: "OpArbitraryFloatPowINTEL", 5881: "OpArbitraryFloatPowRINTEL",
    5882: "OpArbitraryFloatPowNINTEL", 5887: "OpLoopControlINTEL", 5911: "OpAliasDomainDeclINTEL",
    5912: "OpAliasScopeDeclINTEL", 5913: "OpAliasScopeListDeclINTEL", 5923: "OpFixedSqrtALTERA",
    5924: "OpFixedRecipALTERA", 5925: "OpFixedRsqrtALTERA", 5926: "OpFixedSinALTERA",
    5927: "OpFixedCosALTERA", 5928: "OpFixedSinCosALTERA", 5929: "OpFixedSinPiALTERA",
    5930: "OpFixedCosPiALTERA", 5931: "OpFixedSinCosPiALTERA", 5932: "OpFixedLogALTERA",
    5933: "OpFixedExpALTERA", 5934: "OpPtrCastToCrossWorkgroupALTERA",
    5938: "OpCrossWorkgroupCastToPtrALTERA", 5946: "OpReadPipeBlockingALTERA",
    5947: "OpWritePipeBlockingALTERA", 5949: "OpFPGARegALTERA", 6016: "OpRayQueryGetRayTMinKHR",
    6017: "OpRayQueryGetRayFlagsKHR", 6018: "OpRayQueryGetIntersectionTKHR",
    6019: "OpRayQueryGetIntersectionInstanceCustomIndexKHR",
    6020: "OpRayQueryGetIntersectionInstanceIdKHR",
    6021: "OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR",
    6022: "OpRayQueryGetIntersectionGeometryIndexKHR",
    6023: "OpRayQueryGetIntersectionPrimitiveIndexKHR", 6024: "OpRayQueryGetIntersectionBarycentricsKHR",
    6025: "OpRayQueryGetIntersectionFrontFaceKHR",
    6026: "OpRayQueryGetIntersectionCandidateAABBOpaqueKHR",
    6027: "OpRayQueryGetIntersectionObjectRayDirectionKHR",
    6028: "OpRayQueryGetIntersectionObjectRayOriginKHR", 6029: "OpRayQueryGetWorldRayDirectionKHR",
    6030: "OpRayQueryGetWorldRayOriginKHR", 6031: "OpRayQueryGetIntersectionObjectToWorldKHR",
    6032: "OpRayQueryGetIntersectionWorldToObjectKHR", 6035: "OpAtomicFAddEXT",
    6086: "OpTypeBufferSurfaceINTEL", 6090: "OpTypeStructContinuedINTEL",
    6091: "OpConstantCompositeContinuedINTEL", 6092: "OpSpecConstantCompositeContinuedINTEL",
    6096: "OpCompositeConstructContinuedINTEL", 6116: "OpConvertFToBF16INTEL",
    6117: "OpConvertBF16ToFINTEL", 6142: "OpControlBarrierArriveEXT", 6143: "OpControlBarrierWaitEXT",
    6145: "OpArithmeticFenceEXT", 6163: "OpTaskSequenceCreateALTERA", 6164: "OpTaskSequenceAsyncALTERA",
    6165: "OpTaskSequenceGetALTERA", 6166: "OpTaskSequenceReleaseALTERA",
    6199: "OpTypeTaskSequenceALTERA", 6208: "OpSubgroupBitcastShuffleINTEL",
    6217: "OpStochasticRoundFToFINTEL", 6219: "OpClampStochasticRoundFToSINTEL",
    6221: "OpSubgroupBlockPrefetchINTEL", 6231: "OpSubgroup2DBlockLoadINTEL",
    6232: "OpSubgroup2DBlockLoadTransformINTEL", 6233: "OpSubgroup2DBlockLoadTransposeINTEL",
    6234: "OpSubgroup2DBlockPrefetchINTEL", 6235: "OpSubgroup2DBlockStoreINTEL",
    6237: "OpSubgroupMatrixMultiplyAccumulateINTEL", 6242: "OpBitwiseFunctionINTEL",
    6244: "OpUntypedVariableLengthArrayINTEL", 6248: "OpConditionalExtensionINTEL",
    6249: "OpConditionalEntryPointINTEL", 6250: "OpConditionalCapabilityINTEL",
    6251: "OpSpecConstantTargetINTEL", 6252: "OpSpecConstantArchitectureINTEL",
    6253: "OpSpecConstantCapabilitiesINTEL", 6254: "OpConditionalCopyObjectINTEL",
    6258: "OpPredicatedLoadINTEL", 6259: "OpPredicatedStoreINTEL", 6267: "OpPauseINTEL",
    6401: "OpGroupIMulKHR", 6402: "OpGroupFMulKHR", 6403: "OpGroupBitwiseAndKHR",
    6404: "OpGroupBitwiseOrKHR", 6405: "OpGroupBitwiseXorKHR", 6406: "OpGroupLogicalAndKHR",
    6407: "OpGroupLogicalOrKHR", 6408: "OpGroupLogicalXorKHR", 6424: "OpClampConvertFToSINTEL",
    6426: "OpRoundFToTF32INTEL", 6428: "OpMaskedGatherINTEL", 6429: "OpMaskedScatterINTEL",
    6529: "OpConvertHandleToImageINTEL", 6530: "OpConvertHandleToSamplerINTEL",
    6531: "OpConvertHandleToSampledImageINTEL", 6916: "OpFDot2MixAcc32VALVE",
    6917: "OpFDot2MixAcc16VALVE", 6918: "OpFDot4MixAcc32VALVE",
}

CAPABILITY_NAMES = {
    0: "Matrix", 1: "Shader", 2: "Geometry", 3: "Tessellation", 4: "Addresses", 5: "Linkage",
    6: "Kernel", 7: "Vector16", 8: "Float16Buffer", 9: "Float16", 10: "Float64", 11: "Int64",
    12: "Int64Atomics", 13: "ImageBasic", 14: "ImageReadWrite", 15: "ImageMipmap", 17: "Pipes",
    18: "Groups", 19: "DeviceEnqueue", 20: "LiteralSampler", 21: "AtomicStorage", 22: "Int16",
    23: "TessellationPointSize", 24: "GeometryPointSize", 25: "ImageGatherExtended",
    27: "StorageImageMultisample", 28: "UniformBufferArrayDynamicIndexing",
    29: "SampledImageArrayDynamicIndexing", 30: "StorageBufferArrayDynamicIndexing",
    31: "StorageImageArrayDynamicIndexing", 32: "ClipDistance", 33: "CullDistance", 34: "ImageCubeArray",
    35: "SampleRateShading", 36: "ImageRect", 37: "SampledRect", 38: "GenericPointer", 39: "Int8",
    40: "InputAttachment", 41: "SparseResidency", 42: "MinLod", 43: "Sampled1D", 44: "Image1D",
    45: "SampledCubeArray", 46: "SampledBuffer", 47: "ImageBuffer", 48: "ImageMSArray",
    49: "StorageImageExtendedFormats", 50: "ImageQuery", 51: "DerivativeControl",
    52: "InterpolationFunction", 53: "TransformFeedback", 54: "GeometryStreams",
    55: "StorageImageReadWithoutFormat", 56: "StorageImageWriteWithoutFormat", 57: "MultiViewport",
    58: "SubgroupDispatch", 59: "NamedBarrier", 60: "PipeStorage", 61: "GroupNonUniform",
    62: "GroupNonUniformVote", 63: "GroupNonUniformArithmetic", 64: "GroupNonUniformBallot",
    65: "GroupNonUniformShuffle", 66: "GroupNonUniformShuffleRelative", 67: "GroupNonUniformClustered",
    68: "GroupNonUniformQuad", 69: "ShaderLayer", 70: "ShaderViewportIndex", 71: "UniformDecoration",
    4165: "CoreBuiltinsARM", 4166: "TileImageColorReadAccessEXT", 4167: "TileImageDepthReadAccessEXT",
    4168: "TileImageStencilReadAccessEXT", 4174: "TensorsARM",
    4175: "StorageTensorArrayDynamicIndexingARM", 4176: "StorageTensorArrayNonUniformIndexingARM",
    4191: "GraphARM", 4201: "CooperativeMatrixLayoutsARM", 4212: "Float8EXT",
    4213: "Float8CooperativeMatrixEXT", 4228: "Float6EXT", 4229: "Float4EXT",
    4230: "Float8UnsignedE8M0EXT", 4231: "MXInt8EXT", 4232: "BitcastExtractEXT",
    4422: "FragmentShadingRateKHR", 4423: "SubgroupBallotKHR", 4427: "DrawParameters",
    4428: "WorkgroupMemoryExplicitLayoutKHR", 4429: "WorkgroupMemoryExplicitLayout8BitAccessKHR",
    4430: "WorkgroupMemoryExplicitLayout16BitAccessKHR", 4431: "SubgroupVoteKHR",
    4433: "StorageBuffer16BitAccess", 4434: "UniformAndStorageBuffer16BitAccess",
    4435: "StoragePushConstant16", 4436: "StorageInputOutput16", 4437: "DeviceGroup", 4439: "MultiView",
    4441: "VariablePointersStorageBuffer", 4442: "VariablePointers", 4445: "AtomicStorageOps",
    4447: "SampleMaskPostDepthCoverage", 4448: "StorageBuffer8BitAccess",
    4449: "UniformAndStorageBuffer8BitAccess", 4450: "StoragePushConstant8", 4464: "DenormPreserve",
    4465: "DenormFlushToZero", 4466: "SignedZeroInfNanPreserve", 4467: "RoundingModeRTE",
    4468: "RoundingModeRTZ", 4471: "RayQueryProvisionalKHR", 4472: "RayQueryKHR",
    4473: "UntypedPointersKHR", 4478: "RayTraversalPrimitiveCullingKHR", 4479: "RayTracingKHR",
    4484: "TextureSampleWeightedQCOM", 4485: "TextureBoxFilterQCOM", 4486: "TextureBlockMatchQCOM",
    4495: "TileShadingQCOM", 4496: "CooperativeMatrixConversionQCOM", 4498: "TextureBlockMatch2QCOM",
    4504: "BFloat16MulAddQCOM", 4506: "SubgroupSizeQCOM", 4509: "VectorImageOperationsQCOM",
    4539: "MultipleWaitQueuesQCOM", 4543: "ImageGatherLinearQCOM", 4544: "ImageGatherExtendedModesQCOM",
    5008: "Float16ImageAMD", 5009: "ImageGatherBiasLodAMD", 5010: "FragmentMaskAMD",
    5013: "StencilExportEXT", 5015: "ImageReadWriteLodAMD", 5016: "Int64ImageEXT",
    5055: "ShaderClockKHR", 5067: "ShaderEnqueueAMDX", 5087: "QuadControlKHR", 5112: "Int4TypeINTEL",
    5114: "Int4CooperativeMatrixINTEL", 5116: "BFloat16TypeKHR", 5117: "BFloat16DotProductKHR",
    5118: "BFloat16CooperativeMatrixKHR", 5120: "AbortKHR", 5128: "DescriptorHeapEXT",
    5146: "ConstantDataKHR", 5156: "PoisonFreezeKHR", 5181: "WeakLinkageAMD",
    5191: "RayTracingMultiLevelAccelerationStructureAMDX",
    5192: "RayQueryMultiLevelAccelerationStructureAMDX", 5249: "SampleMaskOverrideCoverageNV",
    5251: "GeometryShaderPassthroughNV", 5254: "ShaderViewportIndexLayerEXT",
    5255: "ShaderViewportMaskNV", 5259: "ShaderStereoViewNV", 5260: "PerViewAttributesNV",
    5265: "FragmentFullyCoveredEXT", 5266: "MeshShadingNV", 5282: "ImageFootprintNV",
    5283: "MeshShadingEXT", 5284: "FragmentBarycentricKHR", 5288: "ComputeDerivativeGroupQuadsKHR",
    5291: "FragmentDensityEXT", 5297: "GroupNonUniformPartitionedEXT", 5301: "ShaderNonUniform",
    5302: "RuntimeDescriptorArray", 5303: "InputAttachmentArrayDynamicIndexing",
    5304: "UniformTexelBufferArrayDynamicIndexing", 5305: "StorageTexelBufferArrayDynamicIndexing",
    5306: "UniformBufferArrayNonUniformIndexing", 5307: "SampledImageArrayNonUniformIndexing",
    5308: "StorageBufferArrayNonUniformIndexing", 5309: "StorageImageArrayNonUniformIndexing",
    5310: "InputAttachmentArrayNonUniformIndexing", 5311: "UniformTexelBufferArrayNonUniformIndexing",
    5312: "StorageTexelBufferArrayNonUniformIndexing", 5336: "RayTracingPositionFetchKHR",
    5340: "RayTracingNV", 5341: "RayTracingMotionBlurNV", 5345: "VulkanMemoryModel",
    5346: "VulkanMemoryModelDeviceScope", 5347: "PhysicalStorageBufferAddresses",
    5350: "ComputeDerivativeGroupLinearKHR", 5353: "RayTracingProvisionalKHR",
    5357: "CooperativeMatrixNV", 5363: "FragmentShaderSampleInterlockEXT",
    5372: "FragmentShaderShadingRateInterlockEXT", 5373: "ShaderSMBuiltinsNV",
    5378: "FragmentShaderPixelInterlockEXT", 5379: "DemoteToHelperInvocation",
    5380: "DisplacementMicromapNV", 5381: "RayTracingOpacityMicromapKHR",
    5383: "ShaderInvocationReorderNV", 5388: "ShaderInvocationReorderEXT", 5390: "BindlessTextureNV",
    5391: "RayQueryPositionFetchKHR", 5394: "CooperativeVectorNV", 5404: "AtomicFloat16VectorNV",
    5409: "RayTracingDisplacementMicromapNV", 5414: "RawAccessChainsNV",
    5418: "RayTracingSpheresGeometryNV", 5419: "RayTracingLinearSweptSpheresGeometryNV",
    5423: "PushConstantBanksNV", 5425: "LongVectorEXT", 5426: "Shader64BitIndexingEXT",
    5429: "CooperativeMatrixConversionsEXT", 5430: "CooperativeMatrixReductionsEXT",
    5431: "CooperativeMatrixConversionsNV", 5432: "CooperativeMatrixPerElementOperationsEXT",
    5433: "CooperativeMatrixTensorAddressingNV", 5434: "CooperativeMatrixBlockLoadsNV",
    5435: "CooperativeVectorTrainingNV", 5437: "RayTracingClusterAccelerationStructureNV",
    5438: "CooperativeMatrixGetCoordinateEXT", 5439: "TensorAddressingNV",
    5447: "CooperativeMatrixDecodeVectorNV", 5453: "ShaderEarlyAndLateFragmentTestsEXT",
    5454: "CooperativeVectorEXT", 5455: "CooperativeVectorTrainingEXT", 5568: "SubgroupShuffleINTEL",
    5569: "SubgroupBufferBlockIOINTEL", 5570: "SubgroupImageBlockIOINTEL",
    5579: "SubgroupImageMediaBlockIOINTEL", 5582: "RoundToInfinityINTEL", 5583: "FloatingPointModeINTEL",
    5584: "IntegerFunctions2INTEL", 5603: "FunctionPointersINTEL", 5604: "IndirectReferencesINTEL",
    5606: "AsmINTEL", 5612: "AtomicFloat32MinMaxEXT", 5613: "AtomicFloat64MinMaxEXT",
    5616: "AtomicFloat16MinMaxEXT", 5617: "VectorComputeINTEL", 5619: "VectorAnyINTEL",
    5629: "ExpectAssumeKHR", 5696: "SubgroupAvcMotionEstimationINTEL",
    5697: "SubgroupAvcMotionEstimationIntraINTEL", 5698: "SubgroupAvcMotionEstimationChromaINTEL",
    5817: "VariableLengthArrayINTEL", 5821: "FunctionFloatControlINTEL",
    5824: "FPGAMemoryAttributesALTERA", 5837: "FPFastMathModeINTEL",
    5844: "ArbitraryPrecisionIntegersALTERA", 5845: "ArbitraryPrecisionFloatingPointALTERA",
    5886: "UnstructuredLoopControlsINTEL", 5888: "FPGALoopControlsALTERA", 5892: "KernelAttributesINTEL",
    5897: "FPGAKernelAttributesINTEL", 5898: "FPGAMemoryAccessesALTERA",
    5904: "FPGAClusterAttributesALTERA", 5906: "LoopFuseALTERA", 5908: "FPGADSPControlALTERA",
    5910: "MemoryAccessAliasingINTEL", 5916: "FPGAInvocationPipeliningAttributesALTERA",
    5920: "FPGABufferLocationALTERA", 5922: "ArbitraryPrecisionFixedPointALTERA",
    5935: "USMStorageClassesALTERA", 5939: "RuntimeAlignedAttributeALTERA", 5943: "IOPipesALTERA",
    5945: "BlockingPipesALTERA", 5948: "FPGARegALTERA", 6016: "DotProductInputAll",
    6017: "DotProductInput4x8Bit", 6018: "DotProductInput4x8BitPacked", 6019: "DotProduct",
    6020: "RayCullMaskKHR", 6022: "CooperativeMatrixKHR", 6024: "ReplicatedCompositesEXT",
    6025: "BitInstructions", 6026: "GroupNonUniformRotateKHR", 6029: "FloatControls2", 6030: "FMAKHR",
    6032: "RayTracingOpacityMicromapExecutionModeKHR", 6033: "AtomicFloat32AddEXT",
    6034: "AtomicFloat64AddEXT", 6089: "LongCompositesINTEL", 6094: "OptNoneEXT",
    6095: "AtomicFloat16AddEXT", 6114: "DebugInfoModuleINTEL", 6115: "BFloat16ConversionINTEL",
    6141: "SplitBarrierEXT", 6144: "ArithmeticFenceEXT", 6150: "FPGAClusterAttributesV2ALTERA",
    6161: "FPGAKernelAttributesv2INTEL", 6162: "TaskSequenceALTERA", 6169: "FPMaxErrorINTEL",
    6171: "FPGALatencyControlALTERA", 6174: "FPGAArgumentInterfacesALTERA", 6185: "DeviceBarrierINTEL",
    6187: "GlobalVariableHostAccessINTEL", 6189: "GlobalVariableFPGADecorationsALTERA",
    6207: "SubgroupBitcastShuffleINTEL", 6209: "Float8MatrixMultiplyAccumulateINTEL",
    6210: "Float4MatrixMultiplyAccumulateINTEL", 6215: "FloatConversionsFToFINTEL",
    6216: "FloatConversionsFToSINTEL", 6220: "SubgroupBufferPrefetchINTEL",
    6226: "BFloat16ArithmeticEXT", 6228: "Subgroup2DBlockIOINTEL", 6229: "Subgroup2DBlockTransformINTEL",
    6230: "Subgroup2DBlockTransposeINTEL", 6236: "SubgroupMatrixMultiplyAccumulateINTEL",
    6241: "TernaryBitwiseFunctionINTEL", 6243: "UntypedVariableLengthArrayINTEL",
    6245: "SpecConditionalINTEL", 6246: "FunctionVariantsINTEL", 6255: "AtomicBFloat16AddINTEL",
    6256: "AtomicBFloat16MinMaxINTEL", 6257: "PredicatedIOINTEL",
    6260: "AtomicInt16CompareExchangeINTEL", 6261: "Int16AtomicsINTEL",
    6262: "AtomicBFloat16LoadStoreINTEL", 6265: "RoundedDivideSqrtINTEL", 6266: "PauseINTEL",
    6400: "GroupUniformArithmeticKHR", 6425: "TensorFloat32RoundingINTEL",
    6427: "MaskedGatherScatterINTEL", 6441: "CacheControlsINTEL", 6460: "RegisterLimitsINTEL",
    6528: "BindlessImagesINTEL", 6912: "DotProductFloat16AccFloat32VALVE",
    6913: "DotProductFloat16AccFloat16VALVE", 6914: "DotProductBFloat16AccVALVE",
    6915: "DotProductFloat8AccFloat32VALVE", 7041: "IntrinsicSAMSUNG",
}

EXECUTION_MODEL_NAMES = {
    0: "Vertex", 1: "TessellationControl", 2: "TessellationEvaluation", 3: "Geometry", 4: "Fragment",
    5: "GLCompute", 6: "Kernel", 5267: "TaskNV", 5268: "MeshNV", 5313: "RayGenerationKHR",
    5314: "IntersectionKHR", 5315: "AnyHitKHR", 5316: "ClosestHitKHR", 5317: "MissKHR",
    5318: "CallableKHR", 5364: "TaskEXT", 5365: "MeshEXT",
}


def new_fn_stats():
    return {
        "name": None,
        "execution_model": None,
        "instructions": 0,
        "blocks": 0,
        "phi_nodes": 0,
        "phi_per_block": 0.0,
        "branches": 0,
        "cond_branches": 0,
        "switches": 0,
        "selection_merges": 0,
        "loop_merges": 0,
        "access_chains": 0,
        "loads": 0,
        "stores": 0,
        "variables": 0,
        "fn_variables": 0,
        "function_calls": 0,
        "ext_insts": 0,
        "top_opcodes": {},
    }


COUNTER_KEYS = {
    OP_PHI: "phi_nodes",
    OP_BRANCH: "branches",
    OP_BRANCH_CONDITIONAL: "cond_branches",
    OP_SWITCH: "switches",
    OP_SELECTION_MERGE: "selection_merges",
    OP_LOOP_MERGE: "loop_merges",
    OP_ACCESS_CHAIN: "access_chains",
    OP_IN_BOUNDS_ACCESS_CHAIN: "access_chains",
    OP_LOAD: "loads",
    OP_STORE: "stores",
    OP_FUNCTION_CALL: "function_calls",
    OP_EXT_INST: "ext_insts",
}


def decode_string(words, start):
    """Decode a null-terminated string starting at words[start]."""
    raw = b""
    for word in words[start:]:
        raw += struct.pack("<I", word & 0xFFFFFFFF)
        if b"\x00" in raw:
            break
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def opcode_name(op):
    """Opcode name without the `Op` prefix, matching rspirv's `Op` enum."""
    name = OPCODE_NAMES.get(op, f"Op{op}")
    return name[2:] if name.startswith("Op") else name


def parse_spv(path):
    data = Path(path).read_bytes()
    if len(data) < 20 or len(data) % 4 != 0:
        raise ValueError(f"{path}: not a SPIR-V binary (bad size)")

    words = struct.unpack(f"<{len(data) // 4}I", data)
    if words[0] == SPIRV_MAGIC_BE:
        words = struct.unpack(f">{len(data) // 4}I", data)
    elif words[0] != SPIRV_MAGIC_LE:
        raise ValueError(f"{path}: not a SPIR-V binary (bad magic)")

    functions = {}      # result id -> stats
    entry_points = []   # (execution model, function id, entry name)
    capabilities = []

    current_fn = None
    i = 5
    while i < len(words):
        word0 = words[i]
        wc = word0 >> 16
        op = word0 & 0xFFFF
        if wc == 0 or i + wc > len(words):
            raise ValueError(f"{path}: corrupt instruction stream at word {i}")
        operands = words[i + 1:i + wc]

        if op == OP_CAPABILITY and operands:
            cap = operands[0]
            capabilities.append(CAPABILITY_NAMES.get(cap, f"Capability{cap}"))
        elif op == OP_ENTRY_POINT and len(operands) >= 3:
            entry_points.append((operands[0], operands[1], decode_string(operands, 2)))
        elif op == OP_FUNCTION and len(operands) >= 3:
            current_fn = operands[1]  # result id
            functions[current_fn] = new_fn_stats()
        elif op == OP_FUNCTION_END:
            current_fn = None
        elif op == OP_LABEL:
            if current_fn is not None:
                functions[current_fn]["blocks"] += 1
        elif current_fn is not None:
            # Block-internal instruction (OpFunction/OpFunctionParameter/
            # OpFunctionEnd/OpLabel excluded, matching rspirv block lists).
            fn = functions[current_fn]
            fn["instructions"] += 1
            key = COUNTER_KEYS.get(op)
            if key is not None:
                fn[key] += 1
            elif op == OP_VARIABLE:
                fn["variables"] += 1
                if len(operands) >= 3 and operands[2] == STORAGE_CLASS_FUNCTION:
                    fn["fn_variables"] += 1
            name = opcode_name(op)
            fn["top_opcodes"][name] = fn["top_opcodes"].get(name, 0) + 1

        i += wc

    # Name functions: entry points by declared name, others fn%<result id>.
    # Emit entries as an array in module function-definition order (entry
    # points and helpers interleaved as they appear), matching spirv-stats.
    entry_by_id = {}
    for exec_model, fn_id, name in entry_points:
        entry_by_id[fn_id] = (name, EXECUTION_MODEL_NAMES.get(exec_model, f"ExecutionModel{exec_model}"))

    entries = []
    for fn_id, fn in functions.items():
        if fn_id in entry_by_id:
            fn["name"], fn["execution_model"] = entry_by_id[fn_id]
        else:
            fn["name"] = f"fn%{fn_id}"
        fn["phi_per_block"] = round(fn["phi_nodes"] / (fn["blocks"] or 1), 3)
        fn["top_opcodes"] = [
            [name, count]
            for name, count in sorted(fn["top_opcodes"].items(), key=lambda kv: (-kv[1], kv[0]))[:25]
        ]
        entries.append(fn)

    return {
        "path": str(path),
        "bytes": len(data),
        "functions": len(functions),
        "instructions": sum(f["instructions"] for f in functions.values()),
        "blocks": sum(f["blocks"] for f in functions.values()),
        "capabilities": capabilities,
        "entries": entries,
    }


def find_spv(paths):
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files.extend(sorted(
                f for f in p.rglob("*.spv")
                if "target" not in f.relative_to(p).parts
            ))
        elif p.suffix == ".spv":
            files.append(p)
        else:
            print(f"warning: skipping {p} (not a .spv file or directory)", file=sys.stderr)
    return files


def rust_gpu_rev(lockfile):
    """Extract the pinned rust-gpu commit from a Cargo.lock, if present."""
    try:
        for line in Path(lockfile).read_text().splitlines():
            if "rust-gpu" in line and line.strip().startswith("source = ") and "#" in line:
                return line.split("#", 1)[1].strip().strip('"')
    except OSError:
        pass
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help=".spv files or directories to scan recursively")
    ap.add_argument("-o", "--output", help="write full JSON report to this file")
    ap.add_argument("--markdown", action="store_true", help="print a Markdown summary table to stdout")
    ap.add_argument("--lockfile", help="Cargo.lock used to record the rust-gpu revision in the report")
    args = ap.parse_args()

    files = find_spv(args.paths)
    if not files:
        print("error: no .spv files found", file=sys.stderr)
        return 1

    modules = []
    for f in files:
        try:
            modules.append(parse_spv(f))
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    report = {
        "tool": "spirv_stats.py",
        "schema": "rustgpu-bench/spirv-stats compatible field names and semantics",
        "purpose": "Tier-1 structural SPIR-V fingerprint (Rust-GPU/rust-gpu#315)",
        "rust_gpu_rev": rust_gpu_rev(args.lockfile) if args.lockfile else None,
        "module_count": len(modules),
        "modules": modules,
    }

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    if args.markdown:
        rev = report["rust_gpu_rev"] or "unknown"
        print(f"### SPIR-V structural fingerprint ({len(modules)} modules, rust-gpu `{rev[:12]}`)\n")
        print("| module | entry | instrs | blocks | phi | phi/blk | cond_br | sel_merge | loop_merge | fn vars | calls | ext_insts | bytes |")
        print("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
        for m in modules:
            name = Path(m["path"]).name
            rows = m["entries"] or [{
                "name": "(module total)", "instructions": m["instructions"],
                "blocks": m["blocks"], "phi_nodes": 0, "phi_per_block": 0,
                "cond_branches": 0, "selection_merges": 0, "loop_merges": 0,
                "fn_variables": 0, "function_calls": 0, "ext_insts": 0,
            }]
            for e in rows:
                print(
                    f"| {name} | {e['name']} | {e['instructions']} | {e['blocks']} "
                    f"| {e['phi_nodes']} | {e['phi_per_block']} | {e['cond_branches']} "
                    f"| {e['selection_merges']} | {e['loop_merges']} | {e['fn_variables']} "
                    f"| {e['function_calls']} | {e['ext_insts']} | {m['bytes']} |"
                )
    elif not args.output:
        # default: compact totals
        for m in modules:
            print(f"{Path(m['path']).name}: instrs={m['instructions']} blocks={m['blocks']} funcs={m['functions']} caps={','.join(m['capabilities'])}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

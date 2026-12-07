#include "PromoteMemcpy.hpp"
// #include "MyModuleAnalysisPass.hpp"
#include "../../Error.hpp"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/Support/Regex.h"
#include <llvm/ADT/Twine.h>
#include <llvm/Analysis/InstructionSimplify.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/DebugInfo.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/IR/Type.h>
#include <unordered_set>

#include <ranges>

using namespace llvm;

struct VarFieldInfo {
	std::string VariableName;
	std::vector<std::pair<uint64_t, uint64_t>>
		FieldSizesAndOffsets; // Smallest field sizes in bits
};

void removePromoted(std::ranges::input_range auto &&promoted)
{
	for (auto *MI : promoted) {
		BitCastInst *dst = dyn_cast<BitCastInst>(MI->getRawDest());
		BitCastInst *src = nullptr;
		if (auto *MC = dyn_cast<MemCpyInst>(MI))
			src = dyn_cast<BitCastInst>(MC->getRawSource());

		MI->eraseFromParent();
		if (dst && dst->hasNUses(0))
			dst->eraseFromParent();
		if (src && src->hasNUses(0))
			src->eraseFromParent();
	}
}

auto promoteI64Memset(MemSetInst *MI, SmallVector<llvm::MemIntrinsic *> &promoted)
{
	Type *I64Type = Type::getInt64Ty(MI->getContext());
	Type *I8Type = Type::getInt8Ty(MI->getContext());
	IRBuilder<> builder(MI);

	auto *dst = MI->getDest();
	auto *memset_val = MI->getArgOperand(1);

	auto *memset_val_const = dyn_cast<ConstantInt>(memset_val);
	auto *memset_length_const = dyn_cast<ConstantInt>(MI->getLength());
	if (!memset_val_const || !memset_length_const)
		return false;

	uint64_t len = memset_length_const->getZExtValue();
	uint64_t align = MI->getDestAlign().valueOrOne().value();
	uint64_t step = align >= 8 ? 8 : (align >= 4 ? 4 : (align >= 2 ? 2 : 1));
	uint64_t byteVal = memset_val_const->getZExtValue() & 0xFFULL;
	uint64_t splat = 0;
	for (uint64_t k = 0; k < step; ++k)
		splat |= (byteVal << (k * 8));

	Type *StepTy = IntegerType::get(MI->getContext(), step * 8);
	Value *StepVal = ConstantInt::get(StepTy, splat);

	uint64_t i = 0;
	for (; i + step <= len; i += step) {
		Value *offset = ConstantInt::get(I64Type, i);
		Value *addr = builder.CreateInBoundsGEP(I8Type, dst, offset, "memset.gep");
		builder.CreateStore(StepVal, addr);
	}
	for (; i < len; ++i) {
		Value *offset = ConstantInt::get(I64Type, i);
		Value *addr = builder.CreateInBoundsGEP(I8Type, dst, offset, "memset.gep");
		builder.CreateStore(memset_val_const, addr);
	}

	promoted.push_back(MI);
	return true;
}

void convertMemcpyWithDebugInfo(MemCpyInst *MemCpyToConvert, VarFieldInfo TypeInfo,
				SmallVector<llvm::MemIntrinsic *> &promoted)
{
	std::vector<std::pair<uint64_t, uint64_t>> uninitialisedFields;

	IRBuilder<> builder(MemCpyToConvert);
	LLVMContext &ctx = MemCpyToConvert->getContext();

	Type *int8Type = Type::getInt8Ty(ctx);

	ConstantInt *constLength = llvm::dyn_cast<llvm::ConstantInt>(MemCpyToConvert->getLength());
	uint64_t copyLen = constLength ? constLength->getZExtValue() : UINT64_MAX;

	/* Keep only non-zero fields that fit strictly within copyLen and do not overlap
	 * (e.g. partial-struct copies where DWARF describes the full enclosing struct,
	 * or enum/union debug info with overlapping variants). */
	std::vector<std::pair<uint64_t, uint64_t>> validFields;
	for (const auto &pair : TypeInfo.FieldSizesAndOffsets) {
		uint64_t size = pair.first;
		uint64_t offset = pair.second;
		if (size == 0 || offset >= copyLen || size > copyLen - offset)
			continue;
		validFields.push_back(pair);
	}
	std::sort(validFields.begin(), validFields.end(),
		  [](const auto &a, const auto &b) {
			  return a.second != b.second ? a.second < b.second : a.first < b.first;
		  });

	std::vector<std::pair<uint64_t, uint64_t>> nonOverlapping;
	uint64_t previousEnd = 0;
	for (const auto &pair : validFields) {
		uint64_t size = pair.first;
		uint64_t offset = pair.second;
		if (offset < previousEnd)
			continue;
		if (offset > previousEnd)
			uninitialisedFields.push_back(std::make_pair(previousEnd, offset));
		nonOverlapping.push_back(pair);
		previousEnd = offset + size;
	}
	if (constLength && previousEnd < copyLen) {
		uninitialisedFields.push_back(std::make_pair(previousEnd, copyLen));
	}

	for (const auto &field : nonOverlapping) {
		Value *index = ConstantInt::get(builder.getInt64Ty(), field.second);

		Type *TypeToInsert = IntegerType::get(ctx, field.first * 8);

		Value *srcGEP = builder.CreateGEP(int8Type, MemCpyToConvert->getSource(), index,
						  "debug_src_gep");
		Value *loadedVal = builder.CreateLoad(TypeToInsert, srcGEP, "debug_load");
		Value *destGEP = builder.CreateGEP(int8Type, MemCpyToConvert->getDest(), index,
						   "debug_dest_gep");
		builder.CreateStore(loadedVal, destGEP);
	}

	/* Copy gap/padding bytes one at a time to avoid multi-byte loads
	 * that can span coherence bucket boundaries in MIXER mode. */
	for (int i = 0; i < uninitialisedFields.size(); i++) {
		for (uint64_t j = uninitialisedFields[i].first;
		     j < uninitialisedFields[i].second; ++j) {
			Value *index = ConstantInt::get(builder.getInt64Ty(), j);
			Value *srcGEP = builder.CreateGEP(int8Type,
							  MemCpyToConvert->getSource(),
							  index, "gap_src_gep");
			Value *loadedVal = builder.CreateLoad(int8Type, srcGEP,
							      "gap_load");
			Value *destGEP = builder.CreateGEP(int8Type,
							   MemCpyToConvert->getDest(),
							   index, "gap_dest_gep");
			builder.CreateStore(loadedVal, destGEP);
		}
	}

	promoted.push_back(MemCpyToConvert);

	return;
}

// Helper function to collect field sizes and offsets recursively
void collectFieldSizesAndOffsets(DIDerivedType *Derived, VarFieldInfo &TypeInfo,
				 uint64_t currentOffset,
				 std::unordered_set<DIDerivedType *> &visited)
{
	if (visited.find(Derived) != visited.end()) {
		auto it = std::find_if(
			TypeInfo.FieldSizesAndOffsets.begin(), TypeInfo.FieldSizesAndOffsets.end(),
			[currentOffset, Derived](const std::pair<uint64_t, uint64_t> &entry) {
				return entry.second == currentOffset &&
				       entry.first == Derived->getSizeInBits();
			});
		if (it != TypeInfo.FieldSizesAndOffsets.end()) {
			return;
		}
	}
	visited.insert(Derived);

	if (Derived->getTag() == llvm::dwarf::DW_TAG_member) {

		uint64_t offset = currentOffset + (Derived->getOffsetInBits() / 8);

		auto *newBase = Derived->getBaseType();
		while (newBase) {
			if (auto *RealBase = dyn_cast<DIBasicType>(newBase)) {
				uint64_t size = Derived->getSizeInBits() / 8;
				TypeInfo.FieldSizesAndOffsets.push_back(
					std::make_pair(size, offset));
				break;
			} else if (auto *DerivedBase = dyn_cast<DIDerivedType>(newBase)) {
				collectFieldSizesAndOffsets(DerivedBase, TypeInfo, offset, visited);
				break;
			} else if (auto *CompositeBase = dyn_cast<DICompositeType>(newBase)) {
				if (DINodeArray elements = CompositeBase->getElements()) {
					for (auto element : elements) {
						if (DIDerivedType *Derived2 =
							    dyn_cast<DIDerivedType>(element)) {
							collectFieldSizesAndOffsets(
								Derived2, TypeInfo, offset,
								visited);
						}
					}
				}
				break;
			} else {
				break;
			}
		}
	} else if (Derived->getTag() == llvm::dwarf::DW_TAG_pointer_type) {
		// uint64_t offset = currentOffset + 8;
		// TypeInfo.FieldSizesAndOffsets.push_back(std::make_pair(8, currentOffset + 8));
	} else {
	}
}

VarFieldInfo collectDbgVariableInfo(DILocalVariable *Var)
{
	VarFieldInfo TypeInfo;
	TypeInfo.VariableName = Var->getName().str();
	if (DICompositeType *Type = dyn_cast<DICompositeType>(Var->getType())) {
		if (DINodeArray elements = Type->getElements()) {
			std::unordered_set<DIDerivedType *> visited;
			for (auto element : elements) {
				if (DIDerivedType *Derived = dyn_cast<DIDerivedType>(element)) {
					collectFieldSizesAndOffsets(Derived, TypeInfo, 0, visited);
				}
			}
		}
	}
	return TypeInfo;
}

#if LLVM_VERSION_MAJOR >= 23
VarFieldInfo collectDbgDeclareInfo(DbgVariableRecord *DebugDeclareR)
{
	return collectDbgVariableInfo(DebugDeclareR->getVariable());
}
#else
VarFieldInfo collectDbgDeclareInfo(DbgDeclareInst *DebugDeclareI)
{
	return collectDbgVariableInfo(DebugDeclareI->getVariable());
}
#endif

auto promoteMemcpy(MemCpyInst *MI, SmallVector<llvm::MemIntrinsic *> &promoted) -> bool
{
	ConstantInt *constLength = llvm::dyn_cast<llvm::ConstantInt>(MI->getLength());
	if (!constLength) {
		errs() << " \n Cannot promote memcpy with non-constant length: ";
		MI->dump();
		return false;
	}

	uint64_t lengthValue = constLength->getZExtValue();
	IRBuilder<> builder(MI);
	LLVMContext &ctx = MI->getContext();
	Type *int8Type = Type::getInt8Ty(ctx);
	Value *destPtr = builder.CreateBitCast(MI->getRawDest(), int8Type->getPointerTo());
	Value *srcPtr = builder.CreateBitCast(MI->getRawSource(), int8Type->getPointerTo());

	/* Copy using the largest power-of-2 width <= 8 guaranteed by both source
	 * and destination alignment so accesses never straddle 8-byte MIXER
	 * coherence buckets while cutting event volume up to 8x. */
	uint64_t srcAlign = MI->getSourceAlign().valueOrOne().value();
	uint64_t dstAlign = MI->getDestAlign().valueOrOne().value();
	uint64_t align = std::min(srcAlign, dstAlign);
	uint64_t step = align >= 8 ? 8 : (align >= 4 ? 4 : (align >= 2 ? 2 : 1));
	Type *stepType = IntegerType::get(ctx, step * 8);

	uint64_t i = 0;
	for (; i + step <= lengthValue; i += step) {
		Value *index = ConstantInt::get(builder.getInt64Ty(), i);
		Value *srcGEP = builder.CreateGEP(int8Type, srcPtr, index, "src_gep");
		Value *destGEP = builder.CreateGEP(int8Type, destPtr, index, "dest_gep");
		Value *loadedVal = builder.CreateLoad(stepType, srcGEP, "load_chunk");
		builder.CreateStore(loadedVal, destGEP);
	}
	for (; i < lengthValue; ++i) {
		Value *index = ConstantInt::get(builder.getInt64Ty(), i);
		Value *srcGEP = builder.CreateGEP(int8Type, srcPtr, index, "src_gep");
		Value *destGEP = builder.CreateGEP(int8Type, destPtr, index, "dest_gep");
		Value *loadedVal = builder.CreateLoad(int8Type, srcGEP, "load_byte");
		builder.CreateStore(loadedVal, destGEP);
	}

	promoted.push_back(MI);
	return true;
}

auto PromoteUndefMemset(MemSetInst *MI, SmallVector<llvm::MemIntrinsic *> &promoted)
{
	Type *I8Ty = Type::getInt8Ty(MI->getContext());

	auto *MemsetDest = MI->getDest();

	/* Use stores no wider than the destination alignment to avoid
	 * crossing 8-byte coherence bucket boundaries in MIXER. */
	uint64_t align = 1;
	if (auto *AI = dyn_cast<AllocaInst>(MemsetDest->stripPointerCasts()))
		align = AI->getAlign().value();
	else if (auto destAlign = MI->getDestAlign())
		align = destAlign->value();
	uint64_t stepSize = std::min(align, uint64_t(8));
	Type *StoreTy = IntegerType::get(MI->getContext(), stepSize * 8);
	Value *UndefVal = UndefValue::get(StoreTy);

	Value *Len = MI->getLength();
	if (auto *CI = dyn_cast<ConstantInt>(Len)) {
		uint64_t lengthVal = CI->getZExtValue();

		IRBuilder<> builder(MI);

		for (uint64_t i = 0; i < lengthVal; i += stepSize) {
			Value *Indices[1] = {
				ConstantInt::get(Type::getInt64Ty(MI->getContext()), i)};
			Value *ElemPtr = builder.CreateGEP(I8Ty, MemsetDest,
							   Indices, "elemPtr");
			builder.CreateStore(UndefVal, ElemPtr);
		}

		return true;
	} else {
		abort();
		return false;
	}
}

auto PromoteMemcpy::run(Function &F, FunctionAnalysisManager &FAM) -> PreservedAnalyses
{
	auto modified = false;
	SmallVector<llvm::MemIntrinsic *> promoted;
	int found = 0;

	for (auto &I : instructions(F)) {
		if (auto *MI = dyn_cast<MemCpyInst>(&I)) {
			ConstantInt *constLength =
				llvm::dyn_cast<llvm::ConstantInt>(MI->getLength());
			if (!constLength) {
				WARN_ONCE("memintr-length", "Cannot promote non-constant-length "
							    "mem intrinsic! Skipping...\n");
				continue;
			}

#if LLVM_VERSION_MAJOR >= 23
			auto DbgDeclares = findDVRDeclares(MI->getSource());
#else
			auto DbgDeclares = findDbgDeclares(MI->getSource());
#endif
			if (DbgDeclares.size() == 1) {
				VarFieldInfo TypeInfo = collectDbgDeclareInfo(DbgDeclares[0]);
				if (!TypeInfo.FieldSizesAndOffsets.empty()) {
					found++;
					convertMemcpyWithDebugInfo(MI, TypeInfo, promoted);
					modified = true;
				} else {
					modified |= promoteMemcpy(MI, promoted);
				}
			} else {
				modified |= promoteMemcpy(MI, promoted);
			} //FIXME: This logic is pretty janky. What if there are multiple dbg.declares?
		} else if (auto *MS = dyn_cast<MemSetInst>(&I)) {
			if (auto *UV = dyn_cast<UndefValue>(MS->getArgOperand(1))) {
				modified |= PromoteUndefMemset(MS, promoted);
			} else if (auto *CI = dyn_cast<ConstantInt>(MS->getLength())) {

				modified |= promoteI64Memset(MS, promoted);
			} else {
				Value *Count = MS->getLength();   
				for (User *U : Count->users()) {
					if (auto *SI = dyn_cast<StoreInst>(U)) {
						 Value *Ptr = SI->getPointerOperand();
#if LLVM_VERSION_MAJOR >= 23
						 auto DbgDeclares = findDVRDeclares(Ptr);
#else
						 auto DbgDeclares = findDbgDeclares(Ptr);
#endif
					}
				}
			}
		}
	}
	removePromoted(promoted);
	return modified ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
